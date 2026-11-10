// Build tool: .metal files -> a Swift file with kernel sources as constants (embedded in the program, no files alongside).
// embed-kernels <output.swift> <a.metal> [<b.metal> ...]
import Foundation

let arguments = CommandLine.arguments
let outputPath = arguments[1], kernelPaths = arguments.dropFirst(2)
var out = "// Generated at build time from Kernels/ (embed-kernels) - do not edit.\nenum EmbeddedKernels {\n    static let files: [String: String] = [\n"
for path in kernelPaths {
    let name = URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
    let src = try String(contentsOfFile: path, encoding: .utf8)
    // each source becomes a raw multi-line string literal ####"""...."""####, so it must not contain its terminator
    guard !src.contains("\"\"\"####") else { fatalError("\(path): disallowed sequence in source") }
    out += "        \"\(name)\": ####\"\"\"\n\(src)\n\"\"\"####,\n"
}
out += "    ]\n}\n"
try out.write(toFile: outputPath, atomically: true, encoding: .utf8)
