// A memory as one web page (Save as Web Page…): the website's viewer (server/website/view, copied into the app's Resources/WebViewer
// by make_app.sh with the website's icons, in the website's layout) with the PlayCanvas engine and the memory inside - one .html file
// that opens from the disk (no server) or from any website. The memory is the shared copy (SOG.shareCopy: no ids, dates or recording
// names), whole.
//   Data in the page: script elements per file (class memorooms-engine, memorooms-scene; the first one's data-size = bytes), parts of
//   about PART bytes, each followed by a script that reports the share of the data in so far (the viewer's memoroomsLoading: the
//   loading screen shows it while the page comes in - shown from the first bytes). 7 bits per character of
//   UTF-8 - an ASCII character is 7 bits; NUL, CR and '<' (the HTML parser drops or reads them there) go with the next 7 bits into one
//   2-byte character, code point (1, 2 or 3) << 7 | next. About 8/7 of the file (base64: 4/3); the viewer's unpack reads it back.
//   Any server's charset header leaves it intact (it is UTF-8 throughout).
//   The viewer's Download (server/website/view: webPage) writes the same page in the browser - the two must stay the same.
//   The memory's picture (the link preview's: PreviewModel.linkPreview) in the page head, once, as the style's --poster property (a
//   data URL): the page's background when scripts do not run (Finder's Quick Look and thumbnails show it, not a black page), and the
//   viewer's Embed puts it into the code it gives, so another website shows it before anyone loads the memory - small for that:
//   POSTER_W wide, AVIF of POSTER_QUALITY (about 4-5 times smaller than JPEG at the same look; every current browser shows it), ~30 KB.
import AppKit
import Foundation
import ImageIO
import UniformTypeIdentifiers

enum WebPage {
    /// The website's files: the app's Resources/WebViewer, or the repository's server/website (a development build run from .build).
    static let PART = 1 << 20
    static let POSTER_W = 1200, POSTER_QUALITY = 0.5
    static var site: URL {
        if let bundled = Bundle.main.resourceURL?.appendingPathComponent("WebViewer"),
           FileManager.default.fileExists(atPath: bundled.appendingPathComponent("view/index.html").path) { return bundled }
        return URL(fileURLWithPath: Paths.root).appendingPathComponent("server/website")
    }

    /// Writes the page of `splat` (a Memorooms .sog) titled `title` to `out`; `poster`: a JPEG of the memory, if any.
    static func save(splat: String, title: String, poster: Data? = nil, to out: URL) throws {
        let site = site
        var html = try String(contentsOf: site.appendingPathComponent("view/index.html"), encoding: .utf8)
        // the engine: the file the viewer imports from the site
        guard let match = html.range(of: #"/view/vendor/playcanvas-[^'"]+\.mjs"#, options: .regularExpression) else { throw Fail("web viewer: no engine import") }
        let enginePath = String(html[match])
        let engine = try Data(contentsOf: site.appendingPathComponent(String(enginePath.dropFirst())))
        html = html.replacingOccurrences(of: "<link rel=\"modulepreload\" href=\"\(enginePath)\">\n", with: "")
        // the site's icons inside the page; the memory's name as the page title
        for icon in ["favicon.png", "icon.png"] {
            let data = try Data(contentsOf: site.appendingPathComponent(icon))
            html = html.replacingOccurrences(of: "\"/\(icon)\"", with: "\"data:image/png;base64,\(data.base64EncodedString())\"")
        }
        // the loading screen from the first bytes: the page is tens of MB and the viewer runs only once all of it is in
        // the loading screen, the title and the head's end: each the first occurrence (the viewer's own Download has them in its code,
        // further down - and does the same)
        replaceFirst(&html, "<div id=\"loading\" class=\"message hidden\">", with: "<div id=\"loading\" class=\"message\">")
        let escaped = title.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
        replaceFirst(&html, "<title>Memorooms</title>", with: "<title>\(escaped)</title>")
        if let poster = poster.flatMap(small) {
            // once, as the --poster property: the viewer's Embed reads it; without scripts (Finder's Quick Look and its thumbnails) the
            // viewer never starts and the picture fills the page instead
            replaceFirst(&html, "</head>", with: "<style>html { --poster: url(\"data:image/avif;base64,\(poster.base64EncodedString())\"); } "
                + "html:not(.js) body { background: #000 var(--poster) center / cover no-repeat; } html:not(.js) #loading { display: none; }</style>\n</head>")
        }
        guard let body = html.range(of: "</body>", options: .backwards) else { throw Fail("web viewer: no </body>") }

        let copy = FileManager.default.temporaryDirectory.appendingPathComponent("page-\(UUID().uuidString).sog")
        defer { try? FileManager.default.removeItem(at: copy) }
        try SOG.shareCopy(splat, title: title, to: copy)
        let scene = try Data(contentsOf: copy)

        var page = Data(html[..<body.lowerBound].utf8)
        let files = [("memorooms-engine", engine.count, encode(engine)), ("memorooms-scene", scene.count, encode(scene))]
        let total = files.reduce(0) { $0 + $1.2.count }
        var written = 0
        for (name, size, text) in files {
            var start = text.startIndex, first = true
            while start < text.endIndex {
                var end = min(start + PART, text.endIndex)
                while end < text.endIndex && text[end] & 0xC0 == 0x80 { end += 1 }   // not inside a 2-byte character
                let size = first ? " data-size=\"\(size)\"" : ""
                page.append(Data("<script type=\"application/octet-stream\" class=\"\(name)\"\(size)>".utf8))
                page.append(text[start..<end])
                written += end - start
                page.append(Data(String(format: "</script><script>memoroomsLoading(%.3f)</script>\n", Double(written) / Double(total)).utf8))
                start = end; first = false
            }
        }
        page.append(Data(html[body.lowerBound...].utf8))
        try page.write(to: out, options: .atomic)
    }

    static func replaceFirst(_ text: inout String, _ target: String, with replacement: String) {
        if let range = text.range(of: target) { text.replaceSubrange(range, with: replacement) }
    }

    /// `jpeg` at most POSTER_W wide, as an AVIF of POSTER_QUALITY.
    static func small(_ jpeg: Data) -> Data? {
        guard let source = CGImageSourceCreateWithData(jpeg as CFData, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                                                          kCGImageSourceThumbnailMaxPixelSize: POSTER_W] as CFDictionary) else { return nil }
        let out = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(out, "public.avif" as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: POSTER_QUALITY] as CFDictionary)
        return CGImageDestinationFinalize(destination) ? out as Data : nil
    }

    /// `data` as UTF-8 text, 7 bits per character (the header comment).
    static func encode(_ data: Data) -> Data {
        var out = [UInt8](); out.reserveCapacity(data.count / 7 * 8 + 16)
        data.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
            let n = src.count
            var i = 0, bits: UInt32 = 0, count = 0
            func next() -> UInt8? {                                            // the next 7 bits; the last ones padded with zeros
                if count < 7 {
                    if i < n { bits = (bits << 8) | UInt32(src[i]); i += 1; count += 8 }
                    else if count == 0 { return nil }
                    else { bits <<= UInt32(7 - count); count = 7 }
                }
                count -= 7
                let v = UInt8((bits >> UInt32(count)) & 0x7F); bits &= (1 << UInt32(count)) - 1
                return v
            }
            while let v = next() {
                let held: UInt16 = v == 0x00 ? 1 : v == 0x0D ? 2 : v == 0x3C ? 3 : 0
                if held == 0 { out.append(v); continue }
                let code = held << 7 | UInt16(next() ?? 0)                     // 0x80 ... 0x1FF: two bytes of UTF-8
                out.append(UInt8(0xC0 | code >> 6)); out.append(UInt8(0x80 | code & 0x3F))
            }
        }
        return Data(out)
    }

    /// Asks where (a save panel over `window`), writes the page, shows it in the Finder; an error in an alert.
    /// The memory's picture for the page (its link preview): from `preview` (the memory's open view), else drawn off screen from the file.
    @MainActor static func poster(_ splat: URL, preview: (@MainActor () async -> Data?)?) async -> Data? {
        if let preview, let jpeg = await preview() { return jpeg }
        let model = PreviewModel()
        model.load(Place(dir: URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("page-poster"), title: "", created: Date(), file: splat))
        let deadline = Date().addingTimeInterval(60)
        while model.live == nil && !model.failed && Date() < deadline { try? await Task.sleep(for: .milliseconds(100)) }
        return await model.linkPreview()
    }

    @MainActor static func saveAs(_ place: Place, over window: NSWindow?, preview: (@MainActor () async -> Data?)? = nil) {
        guard let splat = place.file?.path else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.html]
        panel.nameFieldStringValue = "\(place.title).html"
        panel.message = "One file that opens in any web browser, also without internet. You can put it on any website."
        let done = { (answer: NSApplication.ModalResponse) in
            guard answer == .OK, let url = panel.url else { return }
            Task {
                do {
                    let picture = await poster(URL(fileURLWithPath: splat), preview: preview)
                    try await Task.detached { try save(splat: splat, title: place.title, poster: picture, to: url) }.value
                    NSWorkspace.shared.activateFileViewerSelecting([url])
                } catch {
                    let alert = NSAlert(); alert.messageText = "The web page couldn't be saved"; alert.informativeText = error.localizedDescription
                    if let window { alert.beginSheetModal(for: window, completionHandler: nil) } else { alert.runModal() }
                }
            }
        }
        if let window { panel.beginSheetModal(for: window, completionHandler: done) } else { done(panel.runModal()) }
    }
}
