// Build tool: .metal files -> a Swift file with kernel sources as constants (embedded in the program, no files alongside).
// embed-kernels <output.swift> <a.metal> [<b.metal> ...]
import Foundation

let a = CommandLine.arguments
var out = "// Generated at build time from Kernels/ (embed-kernels) - do not edit.\nenum EmbeddedKernels {\n    static let files: [String: String] = [\n"
for p in a.dropFirst(2) {
    let name = URL(fileURLWithPath: p).deletingPathExtension().lastPathComponent
    let src = try String(contentsOfFile: p, encoding: .utf8)
    guard !src.contains("\"\"\"####") else { fatalError("\(p): disallowed sequence in source") }
    out += "        \"\(name)\": ####\"\"\"\n\(src)\n\"\"\"####,\n"
}
out += "    ]\n}\n"
try out.write(toFile: a[1], atomically: true, encoding: .utf8)
