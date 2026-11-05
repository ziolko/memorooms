// Narzędzie budowania: pliki .metal -> plik Swift ze źródłami kerneli jako stałymi (wbudowane w program, bez plików obok).
// embed-kernels <wyjście.swift> <a.metal> [<b.metal> ...]
import Foundation

let a = CommandLine.arguments
var out = "// Wygenerowane przy budowaniu z Kernels/ (embed-kernels) - nie edytować.\nenum EmbeddedKernels {\n    static let files: [String: String] = [\n"
for p in a.dropFirst(2) {
    let name = URL(fileURLWithPath: p).deletingPathExtension().lastPathComponent
    let src = try String(contentsOfFile: p, encoding: .utf8)
    guard !src.contains("\"\"\"####") else { fatalError("\(p): niedozwolona sekwencja w źródle") }
    out += "        \"\(name)\": ####\"\"\"\n\(src)\n\"\"\"####,\n"
}
out += "    ]\n}\n"
try out.write(toFile: a[1], atomically: true, encoding: .utf8)
