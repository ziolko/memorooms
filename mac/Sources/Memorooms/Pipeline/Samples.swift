// Sample memories: videos made from other people's photos - the Zip-NeRF dataset (Barron et al., Google Research, CC BY 4.0) and Simon
// Bethke's garage (Kaggle, CC BY-SA 4.0) - not recorded by us (Source: stated on the tile, before download, and in the result file).
// Sample tiles are always in the grid (until “Delete…”); clicking one creates a place
// with "sample" in place.json, and the first pipeline step ("sample") downloads the video to <place>/capture/video.mov in 100 MB parts
// (like models: ModelStore.download, SHA-256 sums, resuming from the missing part). Files and sums: SampleManifest.swift (package_samples.sh),
// thumbnails: Resources/Samples/<id>.jpg.
import Foundation

enum Samples {
    struct Item: Identifiable {
        let id: String, title: String, seconds: Double, bytes: Int64, sha256: String, parts: [ModelManifest.Part]
        /// User-facing size, rounded to 10 MB: "about 230 MB".
        var sizeText: String {
            let tensOfMB = max(1, Int((Double(bytes) / 1e7).rounded()))
            return "about \(tensOfMB * 10) MB"
        }
    }
    /// Where a sample's photos come from and under which license: the tile's caption, the explanation (tile help, before download),
    /// the links, and the credit written into the splat (memorooms.credit).
    struct Source {
        let caption: String, notOurs: String, credit: String, projectName: String, projectURL: URL, license: String, licenseURL: URL
        var creditLine: String { "Sample, not recorded by Memorooms: \(credit), \(license), \(projectURL.absoluteString)" }
    }
    static let zipNeRF = Source(
        caption: "Sample from Zip-NeRF · Google Research",
        notOurs: "This sample wasn't recorded by Memorooms. It's made from photos in the Zip-NeRF dataset by Barron et al. (Google Research), shared under CC BY 4.0, which we turned into a video.",
        credit: "Zip-NeRF dataset by Barron et al. (Google Research)",
        projectName: "Zip-NeRF project", projectURL: URL(string: "https://jonbarron.info/zipnerf/")!,
        license: "CC BY 4.0", licenseURL: URL(string: "https://creativecommons.org/licenses/by/4.0/")!)
    /// ShareAlike: the video and a memory made from it are adaptations, shared under the same license (stated in notOurs and the credit).
    static let bethke = Source(
        caption: "Sample by Simon Bethke · Kaggle",
        notOurs: "This sample wasn't recorded by Memorooms. It's made from photos of a garage by Simon Bethke, shared on Kaggle under CC BY-SA 4.0, which we turned upright and into a video. Memories made from it are shared under the same license.",
        credit: "Garage by Simon Bethke (photos turned upright and into a video by Memorooms)",
        projectName: "Garage dataset", projectURL: URL(string: "https://www.kaggle.com/datasets/simonbethke/garage")!,
        license: "CC BY-SA 4.0", licenseURL: URL(string: "https://creativecommons.org/licenses/by-sa/4.0/")!)
    static func source(_ id: String) -> Source { id == "garage" ? bethke : zipNeRF }
    static var base: String { ProcessInfo.processInfo.environment["MEMOROOMS_SAMPLES_URL"] ?? SampleManifest.base }
    static var all: [Item] { SampleManifest.samples }
    static func item(_ id: String) -> Item? { all.first { $0.id == id } }

    /// The sample the place is made from (place.json "sample"), otherwise nil.
    static func of(_ placeDir: String) -> Item? {
        PlaceInfo.load(placeDir)?.sample.flatMap(item)
    }
    /// Sample thumbnail (in the app bundle; from the command line - from the source tree).
    static func thumb(_ id: String) -> URL? {
        if let u = Bundle.main.url(forResource: id, withExtension: "jpg", subdirectory: "Samples") { return u }
        let u = URL(fileURLWithPath: "\(Paths.root)/mac/Resources/Samples/\(id).jpg")
        return FileManager.default.fileExists(atPath: u.path) ? u : nil
    }

    /// "sample" step: the sample video to <place>/capture/video.mov (progress by bytes). Parts in <place>/capture/.download are kept after their
    /// sum is verified, so an interrupted download resumes from the first missing one.
    static func run(placeDir: String) throws {
        guard let sample = of(placeDir) else { print("not a sample: \(placeDir)"); return }
        let files = PlaceFiles(placeDir), fileManager = FileManager.default, partsDir = "\(files.capture)/.download"
        let out = URL(fileURLWithPath: files.sampleVideo)
        if fileManager.fileExists(atPath: out.path) { print("video exists: \(out.path)"); return }
        try fileManager.createDirectory(atPath: partsDir, withIntermediateDirectories: true)
        func isDownloaded(_ part: ModelManifest.Part) -> Bool {
            let size = (try? fileManager.attributesOfItem(atPath: "\(partsDir)/\(part.file)")[.size] as? Int64) ?? -1
            return size == part.bytes
        }
        var bytesDone = sample.parts.filter(isDownloaded).reduce(0) { $0 + $1.bytes }
        Progress.report(Double(bytesDone) / Double(sample.bytes))
        print(String(format: "downloading sample %@ (%.0f MB, %d parts)", sample.id, Double(sample.bytes) / 1e6, sample.parts.count))
        for part in sample.parts where !isDownloaded(part) {
            let url = URL(string: base.hasSuffix("/") ? base + part.file : base + "/" + part.file)!
            let partFile = URL(fileURLWithPath: "\(partsDir)/\(part.file)"), downloading = URL(fileURLWithPath: "\(partsDir)/\(part.file).tmp")
            let bytesBefore = bytesDone
            var lastError: Error? = nil
            for attempt in 1...3 {
                do {
                    try ModelStore.download(url, to: downloading) { got in Progress.report(Double(bytesBefore + min(got, part.bytes)) / Double(sample.bytes)) }
                    let sum = try ModelStore.sha256(downloading)
                    guard sum == part.sha256 else { throw Fail("bad SHA-256 sum of part \(part.file): \(sum), expected \(part.sha256)") }
                    lastError = nil; break
                } catch { lastError = error; try? fileManager.removeItem(at: downloading); print("attempt \(attempt): \(error)") }
            }
            if let lastError { throw lastError }
            try? fileManager.removeItem(at: partFile); try fileManager.moveItem(at: downloading, to: partFile)
            bytesDone += part.bytes; Progress.report(Double(bytesDone) / Double(sample.bytes))
        }
        // join the parts into one video and verify it
        let whole = URL(fileURLWithPath: "\(partsDir)/video.mov")
        fileManager.createFile(atPath: whole.path, contents: nil)
        let writer = try FileHandle(forWritingTo: whole)
        for part in sample.parts {
            let reader = try FileHandle(forReadingFrom: URL(fileURLWithPath: "\(partsDir)/\(part.file)"))
            while let chunk = try reader.read(upToCount: 8 << 20), !chunk.isEmpty { writer.write(chunk) }
            try reader.close()
        }
        try writer.close()
        let sum = try ModelStore.sha256(whole)
        guard sum == sample.sha256 else { try? fileManager.removeItem(at: whole); throw Fail("bad SHA-256 sum of video \(sample.id): \(sum), expected \(sample.sha256)") }
        try fileManager.moveItem(at: whole, to: out)
        try? fileManager.removeItem(atPath: partsDir)
        print("done: \(out.path)")
    }
}
