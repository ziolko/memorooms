// Memorooms icon (1024×1024 PNG): warm background (sunset), a simple house with rounded corners and an arched door through which
// warm light falls - “returning to a home you remember”. Drawn as vectors (CoreGraphics), no image files.
//   swift ios/tools/make_icon.swift <output.png>          iOS: full square (the system rounds the corners itself)
//   swift ios/tools/make_icon.swift <output.png> --mac    macOS: 824 px rounded square with a shadow on a transparent background (macOS icon grid)
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let N: CGFloat = 1024, out = CommandLine.arguments[1], mac = CommandLine.arguments.contains("--mac")
let cs = CGColorSpace(name: CGColorSpace.displayP3)!
let ctx = CGContext(data: nil, width: Int(N), height: Int(N), bitsPerComponent: 8, bytesPerRow: 0, space: cs,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
func rgb(_ h: UInt32, _ a: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: cs, components: [CGFloat(h >> 16 & 255) / 255, CGFloat(h >> 8 & 255) / 255, CGFloat(h & 255) / 255, a])!
}
func grad(_ c: [UInt32], _ loc: [CGFloat]) -> CGGradient { CGGradient(colorsSpace: cs, colors: c.map { rgb($0) } as CFArray, locations: loc)! }
// y axis pointing down (as in graphic design tools)
ctx.translateBy(x: 0, y: N); ctx.scaleBy(x: 1, y: -1)
if mac {                                                                    // 824×824 tile (corners ~185 px) with a shadow; drawing inside it
    let tile = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824), cornerWidth: 185, cornerHeight: 185, transform: nil)
    ctx.saveGState(); ctx.setShadow(offset: CGSize(width: 0, height: 12), blur: 30, color: CGColor(gray: 0, alpha: 0.35))
    ctx.addPath(tile); ctx.setFillColor(rgb(0x000000)); ctx.fillPath(); ctx.restoreGState()
    ctx.addPath(tile); ctx.clip()
    ctx.translateBy(x: 100, y: 100); ctx.scaleBy(x: 824 / N, y: 824 / N)
}
// background: diagonal dusk gradient (peach -> coral -> plum) and a soft glow from behind the house
ctx.drawLinearGradient(grad([0xFFC38A, 0xF2785C, 0x9A3F6C], [0, 0.5, 1]), start: CGPoint(x: 150, y: 0), end: CGPoint(x: 874, y: N),
                       options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
ctx.drawRadialGradient(CGGradient(colorsSpace: cs, colors: [rgb(0xFFF1DC, 0.55), rgb(0xFFF1DC, 0)] as CFArray, locations: [0, 1])!,
                       startCenter: CGPoint(x: 512, y: 540), startRadius: 0, endCenter: CGPoint(x: 512, y: 540), endRadius: 470, options: [])
// house: pentagon with rounded corners (fill + stroke in the same color with round joins)
let house = CGMutablePath()
house.addLines(between: [CGPoint(x: 512, y: 248), CGPoint(x: 780, y: 470), CGPoint(x: 780, y: 776), CGPoint(x: 244, y: 776), CGPoint(x: 244, y: 470)])
house.closeSubpath()
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: 18), blur: 40, color: rgb(0x5A1E3C, 0.30))
ctx.beginTransparencyLayer(auxiliaryInfo: nil)                              // shadow of the whole shape at once (no fill shadow on the stroke)
ctx.addPath(house); ctx.setFillColor(rgb(0xFFFBF6)); ctx.setStrokeColor(rgb(0xFFFBF6))
ctx.setLineWidth(56); ctx.setLineJoin(.round); ctx.drawPath(using: .fillStroke)
ctx.endTransparencyLayer()
ctx.restoreGState()
// arched door: warm light from inside (gold at the bottom to honey at the top) with a gentle glow at the threshold
let dw: CGFloat = 176, dx = 512 - dw / 2, top: CGFloat = 548, bottom: CGFloat = 804
let door = CGMutablePath()
door.move(to: CGPoint(x: dx, y: bottom)); door.addLine(to: CGPoint(x: dx, y: top + dw / 2))
door.addArc(center: CGPoint(x: 512, y: top + dw / 2), radius: dw / 2, startAngle: .pi, endAngle: 0, clockwise: false)
door.addLine(to: CGPoint(x: dx + dw, y: bottom)); door.closeSubpath()
ctx.saveGState(); ctx.addPath(door); ctx.clip()
ctx.drawLinearGradient(grad([0xF7A24B, 0xFFD27A, 0xFFE9B0], [0, 0.6, 1]), start: CGPoint(x: 0, y: top), end: CGPoint(x: 0, y: bottom), options: [])
ctx.restoreGState()
// light from the door onto the ground in front of the house (soft wedge)
ctx.saveGState()
let beam = CGMutablePath()
beam.addLines(between: [CGPoint(x: dx, y: bottom), CGPoint(x: dx + dw, y: bottom), CGPoint(x: 512 + 190, y: bottom + 130), CGPoint(x: 512 - 190, y: bottom + 130)]); beam.closeSubpath()
ctx.addPath(beam); ctx.clip()
ctx.drawLinearGradient(CGGradient(colorsSpace: cs, colors: [rgb(0xFFE3A6, 0.40), rgb(0xFFE3A6, 0)] as CFArray, locations: [0, 1])!,
                       start: CGPoint(x: 0, y: bottom), end: CGPoint(x: 0, y: bottom + 130), options: [])
ctx.restoreGState()
let im = ctx.makeImage()!
let d = CGImageDestinationCreateWithURL(URL(fileURLWithPath: out) as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(d, im, nil); CGImageDestinationFinalize(d)
print("icon -> \(out)")
