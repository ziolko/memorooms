// Shared window helpers: thumbnails, frame display, durations, video picking.
import AVFoundation
import AppKit
import CoreImage
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

enum Thumbs {
    static func isFolder(_ u: URL) -> Bool { (try? u.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true }
    /// Place name: the video or directory name; for a directory named like “images” - the name of the directory above it (e.g. alameda/images -> alameda).
    static func title(_ url: URL) -> String {
        if isFolder(url) {
            let name = url.lastPathComponent, lower = name.lowercased()
            let isGenericName = lower.hasPrefix("images") || ["photos", "pictures", "jpg", "frames"].contains(lower)
            return isGenericName ? url.deletingLastPathComponent().lastPathComponent : name
        }
        return url.deletingPathExtension().lastPathComponent
    }
    /// The directory's middle photo, rotated per EXIF, longer side at most side.
    static func photo(_ dir: URL, side: Int) -> CGImage? {
        let photos = Frames.photos(dir.path)
        guard !photos.isEmpty, let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: photos[photos.count / 2]) as CFURL, nil) else { return nil }
        return CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                                            kCGImageSourceThumbnailMaxPixelSize: side] as CFDictionary)
    }
    static func write(_ image: CGImage, _ out: URL) {
        guard let destination = CGImageDestinationCreateWithURL(out as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary); CGImageDestinationFinalize(destination)
    }
    /// Frame from the 3rd second of the video (or the directory's middle photo) as JPEG (place thumbnail).
    static func save(_ video: URL, to out: URL, done: (@Sendable () -> Void)? = nil) {
        if isFolder(video) {
            DispatchQueue.global().async { if let image = photo(video, side: 960) { write(image, out) }; done?() }
            return
        }
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: video))
        generator.appliesPreferredTrackTransform = true; generator.maximumSize = CGSize(width: 960, height: 960)
        generator.generateCGImageAsynchronously(for: CMTime(seconds: 3, preferredTimescale: 600)) { image, _, _ in
            // like write(), but done is not called when writing fails
            guard let image, let destination = CGImageDestinationCreateWithURL(out as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
            CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary); CGImageDestinationFinalize(destination)
            done?()
        }
    }
    /// Estimated number of training frames: photo directory - as many as there are photos; video - nil (from the duration, Job.KEYS_PER_SECOND).
    static func frames(_ video: URL, seconds: Double) -> Int? { isFolder(video) ? Int((seconds * Masks.KEYFRAME_RATE).rounded()) : nil }
    /// Video duration (s); photo directory: as long as a video with the same number of keyframes (Masks.KEYFRAME_RATE per second).
    static func duration(_ video: URL) async -> Double {
        if isFolder(video) { return Double(Frames.photos(video.path).count) / Masks.KEYFRAME_RATE }
        return (try? await AVURLAsset(url: video).load(.duration).seconds) ?? 0
    }
}

func humanTime(_ seconds: Double) -> String {
    let minutes = Int((seconds / 60).rounded())
    if minutes < 1 { return "less than a minute" }
    if minutes < 60 { return minutes == 1 ? "about 1 minute" : "about \(minutes) minutes" }
    let hours = minutes / 60, restRounded = (minutes % 60 + 2) / 5 * 5        // remaining minutes, rounded to 5
    return "about \(hours) hour\(hours > 1 ? "s" : "")" + (restRounded > 0 && restRounded < 60 ? " \(restRounded) minutes" : "")
}

/// Duration as “42 s”, “3 min 5 s” or “1 h 20 min”.
func formatDuration(_ seconds: Double) -> String {
    let total = Int(seconds.rounded())
    if total < 60 { return "\(total) s" }
    if total < 3600 { return "\(total / 60) min \(total % 60) s" }
    return "\(total / 3600) h \(total / 60 % 60) min"
}

/// Choosing a video, a photo directory or a .memorooms recording shared from the iPhone (system dialog).
@MainActor func pickVideo() -> URL? {
    let p = NSOpenPanel(); p.allowedContentTypes = [.movie, .folder] + RecordingImport.types; p.canChooseDirectories = true
    p.message = "Choose a video of a room, a folder of photos taken in order, or a .memorooms recording from your iPhone"; p.prompt = "Choose"
    return p.runModal() == .OK ? p.url : nil
}

/// Back to the memories grid: always the same button in the top left corner (preview, creating, chosen video).
struct BackToMemories: View {
    let action: () -> Void
    var body: some View { Button(action: action) { Label("My memories", systemImage: "chevron.left") }.buttonStyle(.borderless) }
}

/// Working frame for display: without bars (valid_rows from view.json / video.json) and rotated back so that “up” (up_cam) is at the top.
enum FrameLook {
    static let ctx = CIContext()
    static func load(_ path: String, _ dir: URL) -> NSImage? {
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil), var image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        // view.json (written at the start of the frames step), for places from older versions video.json (created only at the end of the step)
        let files = PlaceFiles(dir.path)
        let view = [files.viewJSON, files.videoJSON].lazy.compactMap { path in
            (try? Data(contentsOf: URL(fileURLWithPath: path))).flatMap { try? JSONDecoder().decode(Frames.View.self, from: $0) }
        }.first
        if let rows = view?.valid_rows, rows.count == 2, rows[1] > rows[0],
           let cropped = image.cropping(to: CGRect(x: 0, y: rows[0], width: image.width, height: rows[1] - rows[0])) { image = cropped }
        let up = view?.up_cam ?? [0, -1, 0]                  // world “up” in camera coordinates
        let orientation: CGImagePropertyOrientation?
        if up[0] < -0.5 { orientation = .right }
        else if up[0] > 0.5 { orientation = .left }
        else if up[1] > 0.5 { orientation = .down }
        else { orientation = nil }
        if let orientation {
            let rotated = CIImage(cgImage: image).oriented(orientation)
            if let rendered = ctx.createCGImage(rotated, from: rotated.extent) { image = rendered }
        }
        return NSImage(cgImage: image, size: NSSize(width: image.width, height: image.height))
    }
}
