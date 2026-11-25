// A memory as one web page (Save as Web Page…): the website's viewer (server/website/view, copied into the app's Resources/WebViewer
// by make_app.sh with the website's icons, in the website's layout) with the PlayCanvas engine and the memory inside - one .html file
// that opens from the disk (no server) or from any website. The memory is the shared copy (SOG.shareCopy: no ids, dates or recording
// names), whole.
//   Data in the page: a script element per file (memorooms-engine, memorooms-scene; data-size = bytes), 7 bits per character of
//   UTF-8 - an ASCII character is 7 bits; NUL, CR and '<' (the HTML parser drops or reads them there) go with the next 7 bits into one
//   2-byte character, code point (1, 2 or 3) << 7 | next. About 8/7 of the file (base64: 4/3); the viewer's unpack reads it back.
//   Any server's charset header leaves it intact (it is UTF-8 throughout).
import AppKit
import Foundation
import UniformTypeIdentifiers

enum WebPage {
    /// The website's files: the app's Resources/WebViewer, or the repository's server/website (a development build run from .build).
    static var site: URL {
        if let bundled = Bundle.main.resourceURL?.appendingPathComponent("WebViewer"),
           FileManager.default.fileExists(atPath: bundled.appendingPathComponent("view/index.html").path) { return bundled }
        return URL(fileURLWithPath: Paths.root).appendingPathComponent("server/website")
    }

    /// Writes the page of `splat` (a Memorooms .sog) titled `title` to `out`.
    static func save(splat: String, title: String, to out: URL) throws {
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
        let escaped = title.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
        html = html.replacingOccurrences(of: "<title>Memorooms</title>", with: "<title>\(escaped)</title>")
        guard let body = html.range(of: "</body>", options: .backwards) else { throw Fail("web viewer: no </body>") }

        let copy = FileManager.default.temporaryDirectory.appendingPathComponent("page-\(UUID().uuidString).sog")
        defer { try? FileManager.default.removeItem(at: copy) }
        try SOG.shareCopy(splat, title: title, to: copy)
        let scene = try Data(contentsOf: copy)

        var page = Data(html[..<body.lowerBound].utf8)
        for (id, data) in [("memorooms-engine", engine), ("memorooms-scene", scene)] {
            page.append(Data("<script type=\"application/octet-stream\" id=\"\(id)\" data-size=\"\(data.count)\">".utf8))
            page.append(encode(data))
            page.append(Data("</script>\n".utf8))
        }
        page.append(Data(html[body.lowerBound...].utf8))
        try page.write(to: out, options: .atomic)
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
    @MainActor static func saveAs(_ place: Place, over window: NSWindow?) {
        guard let splat = place.file?.path else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.html]
        panel.nameFieldStringValue = "\(place.title).html"
        panel.message = "One file that opens in any web browser, also without internet. You can put it on any website."
        let done = { (answer: NSApplication.ModalResponse) in
            guard answer == .OK, let url = panel.url else { return }
            Task {
                do {
                    try await Task.detached { try save(splat: splat, title: place.title, to: url) }.value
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
