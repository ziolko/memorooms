// Ikona aplikacji (1024×1024 PNG): dom złożony z miękkich plamek („splatów”) na ciemnym tle, z ciepło świecącym oknem.
//   swift ios/tools/make_icon.swift <wyjście.png>          iOS: pełny kwadrat (system sam zaokrągla rogi)
//   swift ios/tools/make_icon.swift <wyjście.png> --mac    macOS: zaokrąglony kwadrat 824 px z cieniem na przezroczystym tle (siatka ikon macOS)
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let N = 1024, out = CommandLine.arguments[1], mac = CommandLine.arguments.contains("--mac")
let cs = CGColorSpace(name: CGColorSpace.sRGB)!
let ctx = CGContext(data: nil, width: N, height: N, bitsPerComponent: 8, bytesPerRow: 0, space: cs, bitmapInfo: (mac ? CGImageAlphaInfo.premultipliedLast : .noneSkipLast).rawValue)!
func rgb(_ h: UInt32, _ a: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: cs, components: [CGFloat(h >> 16 & 255) / 255, CGFloat(h >> 8 & 255) / 255, CGFloat(h & 255) / 255, a])!
}
if mac {                                                                    // płytka 824×824 (rogi ~185 px) z cieniem; rysunek w niej
    let tile = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824), cornerWidth: 185, cornerHeight: 185, transform: nil)
    ctx.saveGState(); ctx.setShadow(offset: CGSize(width: 0, height: -10), blur: 28, color: CGColor(gray: 0, alpha: 0.35))
    ctx.addPath(tile); ctx.setFillColor(CGColor(gray: 0, alpha: 1)); ctx.fillPath(); ctx.restoreGState()
    ctx.addPath(tile); ctx.clip()
    ctx.translateBy(x: 100, y: 100); ctx.scaleBy(x: 824 / 1024, y: 824 / 1024)
}
// tło: pionowy gradient (układ CG: y w górę)
ctx.drawLinearGradient(CGGradient(colorsSpace: cs, colors: [rgb(0x0F1526), rgb(0x24324F)] as CFArray, locations: [0, 1])!,
                       start: CGPoint(x: 0, y: 0), end: CGPoint(x: 0, y: N), options: [])
// powtarzalny los
var seed: UInt64 = 0x5EED
func rnd() -> CGFloat { seed = seed &* 6364136223846793005 &+ 1442695040888963407; return CGFloat(seed >> 11) / CGFloat(1 << 53) }

// kształt domu (współrzędne w układzie y w dół, potem odwrócone)
let wall = CGRect(x: 232, y: 470, width: 560, height: 370)
let roof = [CGPoint(x: 160, y: 500), CGPoint(x: 512, y: 190), CGPoint(x: 864, y: 500)]
let door = CGRect(x: 445, y: 640, width: 134, height: 200)
let window = CGRect(x: 296, y: 550, width: 112, height: 112), window2 = CGRect(x: 616, y: 550, width: 112, height: 112)
func inTri(_ p: CGPoint) -> Bool {
    func s(_ a: CGPoint, _ b: CGPoint) -> CGFloat { (p.x - b.x) * (a.y - b.y) - (a.x - b.x) * (p.y - b.y) }
    let d1 = s(roof[0], roof[1]), d2 = s(roof[1], roof[2]), d3 = s(roof[2], roof[0])
    return !((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0))
}
func colour(_ p: CGPoint) -> (UInt32, CGFloat)? {
    if door.contains(p) { return (0x2F7A78, 0.95) }
    if window.contains(p) || window2.contains(p) { return (0xFFC857, 1) }
    if inTri(p) && p.y < 500 { return (rnd() < 0.5 ? 0xD9614C : 0xE58A5E, 0.9) }
    if wall.contains(p) { return (rnd() < 0.5 ? 0xF4E6C8 : 0xEAD3A8, 0.85) }
    return nil
}
func splat(_ p: CGPoint, _ r: CGFloat, _ c: UInt32, _ a: CGFloat) {
    let q = CGPoint(x: p.x, y: CGFloat(N) - p.y)
    ctx.drawRadialGradient(CGGradient(colorsSpace: cs, colors: [rgb(c, a), rgb(c, a * 0.55), rgb(c, 0)] as CFArray, locations: [0, 0.45, 1])!,
                           startCenter: q, startRadius: 0, endCenter: q, endRadius: r, options: [])
}
// podkład: pełne kształty (bez prześwitów tła między plamkami)
func fill(_ path: CGPath, _ c: UInt32) {
    var t = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: CGFloat(N))
    ctx.addPath(path.copy(using: &t)!); ctx.setFillColor(rgb(c)); ctx.fillPath()
}
let roofPath = CGMutablePath(); roofPath.addLines(between: roof + [roof[0]])
fill(roofPath, 0xDC7052)
fill(CGPath(rect: wall.insetBy(dx: 6, dy: 0).offsetBy(dx: 0, dy: 2), transform: nil), 0xEFDDB8)
fill(CGPath(rect: door.insetBy(dx: 8, dy: 8), transform: nil), 0x2F7A78)
for w in [window, window2] { fill(CGPath(rect: w.insetBy(dx: 8, dy: 8), transform: nil), 0xFFC857) }
// poświata okien pod plamkami
for w in [window, window2] { splat(CGPoint(x: w.midX, y: w.midY), 150, 0xFFB347, 0.35) }
// plamki: najpierw duże, potem coraz drobniejsze (krawędzie ostrzeją jak w treningu splatów)
for (count, rMin, rMax) in [(500, 14.0, 24.0), (2500, 6.0, 11.0)] as [(Int, CGFloat, CGFloat)] {
    var placed = 0
    while placed < count {
        let p = CGPoint(x: 180 + rnd() * 664, y: 210 + rnd() * 610)
        guard let (c, a) = colour(p) else { continue }
        splat(p, rMin + rnd() * (rMax - rMin), c, a); placed += 1
    }
}
let im = ctx.makeImage()!
let d = CGImageDestinationCreateWithURL(URL(fileURLWithPath: out) as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(d, im, nil); CGImageDestinationFinalize(d)
print("ikona -> \(out)")
