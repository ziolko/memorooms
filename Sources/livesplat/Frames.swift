// Krok 1 (stage3/steps/s01_frames.py): klatki z filmu, co EVERY-ta. Dekodowanie AVFoundation do BGRA w przestrzeni Rec.709 (film HDR
// mapowany do SDR przy dekodowaniu), obrót jak wyświetlany obraz, pionowy dodatkowo w lewo (góra obrazu = lewa strona klatki),
// szerokość 1920, czarne pasy dopełniające do 4:3 (1920×1440); valid.png = obszar obrazu (255). Ostrość klatki = wariancja
// laplasjanu szarości (640 px, bez pasów) - do wyboru klatek kluczowych w kroku 2.
// Zamiast filmu może być katalog zdjęć (runPhotos): każde zdjęcie to klatka, kolejność według nazw.
// Zapis <D>/video/f_<n>.jpg, <D>/valid.png, <D>/video.json (klatki: plik, czas, ostrość; up_cam = kierunek „w górę” obrazu w układzie kamery).
import Accelerate
import AVFoundation
import CoreVideo
import Foundation
import ImageIO

enum Frames {
    static let W = 1920, H = 1440                                               // największy rozmiar klatek (film co najmniej 1920 szeroki)
    static let RATE = 15.0                                                      // docelowo klatek/s (30 kl./s: co druga)
    /// Co która klatka filmu: ~RATE klatek/s niezależnie od kl./s filmu (30 -> 2, 60 -> 4, 10 -> 1).
    static func every(_ fps: Double) -> Int { max(1, Int((fps / RATE).rounded())) }
    /// Szerokość klatek: wielokrotność 640 (tekstury sesji 640×480 = całkowite zmniejszenie), najwyżej W; film może być powiększony
    /// o najwyżej UPSCALE (7.11: film 1918 px, bo AVFoundation mnoży szerokość przez proporcję piksela, schodził do 1280 zamiast 1920).
    static let UPSCALE = 0.05
    static func width(_ srcW: Int) -> Int { 640 * max(1, min(W / 640, Int((Double(srcW) / 640 * (1 + UPSCALE)).rounded(.down)))) }
    static let HFOV = 95.0                                                      // startowy poziomy kąt widzenia (iPhone 0.5×); ogniskową wyznacza COLMAP

    struct FrameRec: Codable { let file: String; let time: Double; let sharp: Double }
    struct Video: Codable {
        let source: String; let fps: Double; let width: Int; let height: Int; let valid_rows: [Int]; let up_cam: [Double]
        let f: Double; let cx: Double; let cy: Double; let frames: [FrameRec]
    }

    /// Wycinek i „góra” klatek od razu przy starcie kroku (<D>/view.json): podgląd w oknie pokazuje klatki prosto, zanim powstanie video.json.
    static func writeView(_ D: String, rows: [Int], up: [Double]) throws {
        try JSONSerialization.data(withJSONObject: ["valid_rows": rows, "up_cam": up]).write(to: URL(fileURLWithPath: "\(D)/view.json"))
    }

    /// Obrót klatki o wielokrotność 90° zgodnie z ruchem wskazówek (BGR).
    static func rotate(_ im: Image8, cw: Int) -> Image8 {
        let r = ((cw % 360) + 360) % 360
        if r == 0 { return im }
        let ow = r == 180 ? im.w : im.h, oh = r == 180 ? im.h : im.w
        var o = Image8(w: ow, h: oh, c: 3)
        for y in 0..<im.h {
            for x in 0..<im.w {
                let (nx, ny): (Int, Int) = r == 90 ? (im.h - 1 - y, x) : r == 180 ? (im.w - 1 - x, im.h - 1 - y) : (y, im.w - 1 - x)
                for ch in 0..<3 { o.px[(ny * ow + nx) * 3 + ch] = im.px[(y * im.w + x) * 3 + ch] }
            }
        }
        return o
    }

    /// Zmiana rozmiaru wysokiej jakości (vImage, Lanczos).
    static func resize(_ im: Image8, _ w: Int, _ h: Int) -> Image8 {
        if im.w == w && im.h == h { return im }
        var argb = [UInt8](repeating: 255, count: im.w * im.h * 4)
        for i in 0..<(im.w * im.h) { argb[4 * i + 1] = im.px[3 * i + 2]; argb[4 * i + 2] = im.px[3 * i + 1]; argb[4 * i + 3] = im.px[3 * i] }
        var out = [UInt8](repeating: 0, count: w * h * 4)
        argb.withUnsafeMutableBytes { s in
            out.withUnsafeMutableBytes { d in
                var src = vImage_Buffer(data: s.baseAddress, height: vImagePixelCount(im.h), width: vImagePixelCount(im.w), rowBytes: im.w * 4)
                var dst = vImage_Buffer(data: d.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
                vImageScale_ARGB8888(&src, &dst, nil, vImage_Flags(kvImageHighQualityResampling))
            }
        }
        var o = Image8(w: w, h: h, c: 3)
        for i in 0..<(w * h) { o.px[3 * i] = out[4 * i + 3]; o.px[3 * i + 1] = out[4 * i + 2]; o.px[3 * i + 2] = out[4 * i + 1] }
        return o
    }

    static func run(src: String, D: String) async throws {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        if fm.fileExists(atPath: src, isDirectory: &isDir), isDir.boolValue { try runPhotos(dir: src, D: D); return }
        try fm.createDirectory(atPath: "\(D)/video", withIntermediateDirectories: true)
        for f in try fm.contentsOfDirectory(atPath: "\(D)/video") { try fm.removeItem(atPath: "\(D)/video/\(f)") }
        let asset = AVURLAsset(url: URL(fileURLWithPath: src))
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw Fail("brak ścieżki wideo w \(src)") }
        let (tf, size, fpsF) = try await track.load(.preferredTransform, .naturalSize, .nominalFrameRate)
        let fps = Double(fpsF), total = max(1, Int(try await asset.load(.duration).seconds * fps))
        // obrót wyświetlania z macierzy (wielokrotność 90°), potem pionowy obraz w lewo
        let disp = Int((atan2(Double(tf.b), Double(tf.a)) * 180 / .pi).rounded())
        let dw = abs(disp) % 180 == 90 ? Int(size.height) : Int(size.width), dh = abs(disp) % 180 == 90 ? Int(size.width) : Int(size.height)
        let portrait = dh > dw
        let rot = disp - (portrait ? 90 : 0)
        let upCam: [Double] = portrait ? [-1, 0, 0] : [0, -1, 0]
        let (lw, lh) = portrait ? (dh, dw) : (dw, dh)
        let W = Frames.width(lw), H = W * 3 / 4, EVERY = Frames.every(fps)          // (zasłaniają stałe: rozmiar i krok z tego filmu)
        let hs = Int((Double(lh) * Double(W) / Double(lw) / 2).rounded()) * 2, top = (H - hs) / 2
        let reader = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                        AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]])
        out.alwaysCopiesSampleData = false
        reader.add(out)
        guard reader.startReading() else { throw Fail("dekodowanie nieudane: \(String(describing: reader.error))") }
        var valid = Image8(w: W, h: H, c: 1)
        for y in top..<(top + hs) { for x in 0..<W { valid.px[y * W + x] = 255 } }
        try valid.write("\(D)/valid.png")
        try writeView(D, rows: [top, top + hs], up: upCam)
        var recs = [FrameRec?](); let lock = NSLock(); let group = DispatchGroup(); let q = DispatchQueue(label: "jpeg", attributes: .concurrent)
        let sem = DispatchSemaphore(value: 8)
        var n = 0, k = 0; var t0: Double? = nil
        while let sb = out.copyNextSampleBuffer() {
            defer { n += 1; if n % 60 == 0 { Progress.report(Double(n) / Double(total)) } }
            guard n % EVERY == 0, let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            let bw = CVPixelBufferGetWidth(pb), bh = CVPixelBufferGetHeight(pb), rb = CVPixelBufferGetBytesPerRow(pb)
            let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
            var raw = Image8(w: bw, h: bh, c: 3)
            for y in 0..<bh { for x in 0..<bw { for ch in 0..<3 { raw.px[(y * bw + x) * 3 + ch] = base[y * rb + 4 * x + ch] } } }
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
            let pts = CMSampleBufferGetPresentationTimeStamp(sb).seconds; if t0 == nil { t0 = pts }
            let time = pts - t0!                                                // czas z znacznika klatki (nie z zaokrąglonej liczby klatek na sekundę)
            let idx = k; k += 1
            lock.lock(); recs.append(nil); lock.unlock()
            sem.wait(); group.enter()
            q.async {
                defer { sem.signal(); group.leave() }
                let img = resize(rotate(raw, cw: rot), W, hs)
                var full = Image8(w: W, h: H, c: 3)
                full.px.replaceSubrange((top * W * 3)..<((top + hs) * W * 3), with: img.px)
                let name = String(format: "f_%05d.jpg", idx)
                do { try full.writeJPEG("\(D)/video/\(name)") } catch { fatalError("\(error)") }
                let sharp = (img.shrink(W / 640).laplacianVar() * 10).rounded() / 10
                lock.lock(); recs[idx] = FrameRec(file: name, time: time, sharp: sharp); lock.unlock()
            }
        }
        group.wait()
        if reader.status == .failed { throw Fail("dekodowanie przerwane: \(String(describing: reader.error))") }
        let fx = Double(W) / 2 / tan(HFOV * .pi / 180 / 2)
        let v = Video(source: (src as NSString).standardizingPath.hasPrefix("/") ? src : fm.currentDirectoryPath + "/" + src, fps: fps, width: W, height: H,
                      valid_rows: [top, top + hs], up_cam: upCam, f: fx, cx: Double(W) / 2, cy: Double(H) / 2, frames: recs.map { $0! })
        try JSONEncoder().encode(v).write(to: URL(fileURLWithPath: "\(D)/video.json"))
        print("GOTOWE: \(k) klatek \(W)×\(H) (obraz \(W)×\(hs), pasy \(top) px; film \(lw)×\(lh)\(W > lw ? ", powiększony" : "")), \(String(format: "%.2f", fps)) kl./s -> \(D)")
    }

    // MARK: katalog zdjęć (8.11: np. rozpakowane Zip-NeRF zamiast filmu)

    static let PHOTO_EXT: Set<String> = ["jpg", "jpeg", "png", "heic", "heif", "tif", "tiff"]
    /// Zdjęcia katalogu w kolejności nazw (jak w Finderze: 2 przed 10); kolejność = kolejność ujęć (dopasowanie sąsiadów w kroku 3).
    static func photos(_ dir: String) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? [])
            .filter { !$0.hasPrefix(".") && PHOTO_EXT.contains(($0 as NSString).pathExtension.lowercased()) }
            .sorted { $0.localizedStandardCompare($1) == .orderedAscending }
            .map { "\(dir)/\($0)" }
    }

    /// Zdjęcie jako BGR, obrócone wg EXIF, dłuższy bok najwyżej maxSide (dekodowanie ImageIO od razu w mniejszym rozmiarze).
    static func loadPhoto(_ path: String, maxSide: Int) throws -> Image8 {
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let im = CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                                                    kCGImageSourceCreateThumbnailWithTransform: true,
                                                                    kCGImageSourceThumbnailMaxPixelSize: maxSide] as CFDictionary)
        else { throw Fail("nie da się odczytać \(path)") }
        let w = im.width, h = im.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let ctx = CGContext(data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.draw(im, in: CGRect(x: 0, y: 0, width: w, height: h))
        var o = Image8(w: w, h: h, c: 3)
        for i in 0..<(w * h) { o.px[3 * i] = rgba[4 * i + 2]; o.px[3 * i + 1] = rgba[4 * i + 1]; o.px[3 * i + 2] = rgba[4 * i] }
        return o
    }

    /// Krok 1 dla katalogu zdjęć: każde zdjęcie = klatka (jak film), te same pasy/obrót/szerokość co dla filmu według pierwszego zdjęcia;
    /// czas i-tego zdjęcia = i / Masks.KEY_RATE, więc krok 2 bierze wszystkie zdjęcia (bez wyboru najostrzejszej z okna).
    static func runPhotos(dir: String, D: String) throws {
        let fm = FileManager.default
        try fm.createDirectory(atPath: "\(D)/video", withIntermediateDirectories: true)
        for f in try fm.contentsOfDirectory(atPath: "\(D)/video") { try fm.removeItem(atPath: "\(D)/video/\(f)") }
        let files = photos(dir)
        guard files.count >= 10 else { throw Fail("za mało zdjęć w \(dir): \(files.count)") }
        let first = try loadPhoto(files[0], maxSide: 100_000)                 // rozmiar i orientacja zdjęć z pierwszego
        let portrait = first.h > first.w
        let (lw, lh) = portrait ? (first.h, first.w) : (first.w, first.h)
        let W = Frames.width(lw), H = W * 3 / 4
        let hs = min(H, Int((Double(lh) * Double(W) / Double(lw) / 2).rounded()) * 2), top = (H - hs) / 2
        let upCam: [Double] = portrait ? [-1, 0, 0] : [0, -1, 0]
        var valid = Image8(w: W, h: H, c: 1)
        for y in top..<(top + hs) { for x in 0..<W { valid.px[y * W + x] = 255 } }
        try valid.write("\(D)/valid.png")
        try writeView(D, rows: [top, top + hs], up: upCam)
        var recs = [FrameRec?](repeating: nil, count: files.count), bad = [String]()
        let lock = NSLock(), rate = Masks.KEY_RATE
        DispatchQueue.concurrentPerform(iterations: files.count) { i in
            do {
                var im = try loadPhoto(files[i], maxSide: 2 * W)
                if (im.h > im.w) != portrait { throw Fail("inna orientacja niż pierwsze zdjęcie") }
                if portrait { im = rotate(im, cw: -90) }
                if abs(Double(im.h) / Double(im.w) - Double(lh) / Double(lw)) > 0.01 { throw Fail("inne proporcje niż pierwsze zdjęcie") }
                let img = resize(im, W, hs)
                var full = Image8(w: W, h: H, c: 3)
                full.px.replaceSubrange((top * W * 3)..<((top + hs) * W * 3), with: img.px)
                let name = String(format: "f_%05d.jpg", i)
                try full.writeJPEG("\(D)/video/\(name)")
                let sharp = (img.shrink(W / 640).laplacianVar() * 10).rounded() / 10
                lock.lock(); recs[i] = FrameRec(file: name, time: Double(i) / rate, sharp: sharp); lock.unlock()
            } catch {
                lock.lock(); bad.append("\((files[i] as NSString).lastPathComponent): \(error)"); lock.unlock()
            }
            if i % 20 == 0 { Progress.report(Double(i) / Double(files.count)) }
        }
        if !bad.isEmpty { throw Fail("\(bad.count) zdjęć nie pasuje albo nie da się odczytać, np. \(bad.sorted()[0])") }
        let fx = Double(W) / 2 / tan(HFOV * .pi / 180 / 2)
        let v = Video(source: dir, fps: rate, width: W, height: H, valid_rows: [top, top + hs], up_cam: upCam, f: fx,
                      cx: Double(W) / 2, cy: Double(H) / 2, frames: recs.map { $0! })
        try JSONEncoder().encode(v).write(to: URL(fileURLWithPath: "\(D)/video.json"))
        print("GOTOWE: \(files.count) zdjęć -> klatki \(W)×\(H) (obraz \(W)×\(hs), pasy \(top) px; zdjęcia \(lw)×\(lh)\(W > lw ? ", powiększone" : "")) -> \(D)")
    }
}
