// Memorooms icon (1024×1024 PNG): warm background (sunset), a simple house with rounded corners and an arched door through which
// warm light falls - “returning to a home you remember”. Drawn as vectors (CoreGraphics), no image files.
//   swift ios/tools/make_icon.swift <output.png>          iOS: full square (the system rounds the corners itself)
//   swift ios/tools/make_icon.swift <output.png> --mac    macOS: 824 px rounded square with a shadow on a transparent background (macOS icon grid)
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let size: CGFloat = 1024
let outputPath = CommandLine.arguments[1]
let forMac = CommandLine.arguments.contains("--mac")
let colorSpace = CGColorSpace(name: CGColorSpace.displayP3)!
let ctx = CGContext(data: nil, width: Int(size), height: Int(size), bitsPerComponent: 8, bytesPerRow: 0, space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!

/// Color from a 0xRRGGBB hex value.
func rgb(_ hex: UInt32, _ alpha: CGFloat = 1) -> CGColor {
    let red = CGFloat(hex >> 16 & 255) / 255, green = CGFloat(hex >> 8 & 255) / 255, blue = CGFloat(hex & 255) / 255
    return CGColor(colorSpace: colorSpace, components: [red, green, blue, alpha])!
}
func gradient(_ hexColors: [UInt32], _ locations: [CGFloat]) -> CGGradient {
    CGGradient(colorsSpace: colorSpace, colors: hexColors.map { rgb($0) } as CFArray, locations: locations)!
}
/// One color fading from `alpha` to fully transparent.
func fadeOut(_ hex: UInt32, from alpha: CGFloat) -> CGGradient {
    CGGradient(colorsSpace: colorSpace, colors: [rgb(hex, alpha), rgb(hex, 0)] as CFArray, locations: [0, 1])!
}

// y axis pointing down (as in graphic design tools)
ctx.translateBy(x: 0, y: size); ctx.scaleBy(x: 1, y: -1)
if forMac {                                                                 // 824×824 tile (corners ~185 px) with a shadow; drawing inside it
    let tileInset: CGFloat = 100, tileSize: CGFloat = 824
    let tile = CGPath(roundedRect: CGRect(x: tileInset, y: tileInset, width: tileSize, height: tileSize), cornerWidth: 185, cornerHeight: 185, transform: nil)
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: 12), blur: 30, color: CGColor(gray: 0, alpha: 0.35))
    ctx.addPath(tile); ctx.setFillColor(rgb(0x000000)); ctx.fillPath()
    ctx.restoreGState()
    ctx.addPath(tile); ctx.clip()
    ctx.translateBy(x: tileInset, y: tileInset); ctx.scaleBy(x: tileSize / size, y: tileSize / size)
}
// background: diagonal dusk gradient (peach -> coral -> plum) and a soft glow from behind the house
ctx.drawLinearGradient(gradient([0xFFC38A, 0xF2785C, 0x9A3F6C], [0, 0.5, 1]), start: CGPoint(x: 150, y: 0), end: CGPoint(x: 874, y: size),
                       options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
let glowCenter = CGPoint(x: 512, y: 540)
ctx.drawRadialGradient(fadeOut(0xFFF1DC, from: 0.55),
                       startCenter: glowCenter, startRadius: 0, endCenter: glowCenter, endRadius: 470, options: [])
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
let doorWidth: CGFloat = 176, doorLeft = 512 - doorWidth / 2, doorRight = doorLeft + doorWidth
let doorTop: CGFloat = 548, doorBottom: CGFloat = 804
let archRadius = doorWidth / 2, archCenter = CGPoint(x: 512, y: doorTop + archRadius)
let door = CGMutablePath()
door.move(to: CGPoint(x: doorLeft, y: doorBottom)); door.addLine(to: CGPoint(x: doorLeft, y: archCenter.y))
door.addArc(center: archCenter, radius: archRadius, startAngle: .pi, endAngle: 0, clockwise: false)
door.addLine(to: CGPoint(x: doorRight, y: doorBottom)); door.closeSubpath()
ctx.saveGState(); ctx.addPath(door); ctx.clip()
ctx.drawLinearGradient(gradient([0xF7A24B, 0xFFD27A, 0xFFE9B0], [0, 0.6, 1]), start: CGPoint(x: 0, y: doorTop), end: CGPoint(x: 0, y: doorBottom), options: [])
ctx.restoreGState()
// light from the door onto the ground in front of the house (soft wedge)
let beamHalfWidth: CGFloat = 190, beamLength: CGFloat = 130, beamEnd = doorBottom + beamLength
ctx.saveGState()
let beam = CGMutablePath()
beam.addLines(between: [CGPoint(x: doorLeft, y: doorBottom), CGPoint(x: doorRight, y: doorBottom),
                        CGPoint(x: 512 + beamHalfWidth, y: beamEnd), CGPoint(x: 512 - beamHalfWidth, y: beamEnd)])
beam.closeSubpath()
ctx.addPath(beam); ctx.clip()
ctx.drawLinearGradient(fadeOut(0xFFE3A6, from: 0.40), start: CGPoint(x: 0, y: doorBottom), end: CGPoint(x: 0, y: beamEnd), options: [])
ctx.restoreGState()
let image = ctx.makeImage()!
let destination = CGImageDestinationCreateWithURL(URL(fileURLWithPath: outputPath) as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(destination, image, nil); CGImageDestinationFinalize(destination)
print("icon -> \(outputPath)")
