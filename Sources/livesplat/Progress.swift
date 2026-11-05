// Postęp kroku dla okna (GUI uruchamia `livesplat run` jako proces potomny i czyta wiersze "@@P <ułamek 0..1>" z wyjścia);
// w trybie wiersza poleceń nic nie wypisuje.
import Foundation

enum Progress {
    static let on = ProcessInfo.processInfo.environment["LIVESPLAT_PROGRESS"] == "1"
    static func report(_ f: Double) { if on { print(String(format: "@@P %.4f", min(max(f, 0), 1))) } }
}

/// Zasoby: kernele wbudowane (wtyczka EmbedKernels); modele na razie poza programem: zmienna środowiska, potem bieżący katalog (korzeń projektu), potem drzewo źródeł
/// tego pliku (okno uruchomione z Findera / dowolnego katalogu).
enum Paths {
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().path
    static func find(_ env: String, _ rel: String) -> String {
        if let e = ProcessInfo.processInfo.environment[env] { return e }
        let cwd = FileManager.default.currentDirectoryPath + "/" + rel
        return FileManager.default.fileExists(atPath: cwd) ? cwd : root + "/" + rel
    }
    static var models: String { find("LIVESPLAT_MODELS", "swift/models") }
    /// Źródło kernela (project, raster, util): wbudowane w program; LIVESPLAT_KERNELS=<katalog> - z plików (próby bez przebudowy).
    static func kernel(_ name: String) throws -> String {
        if let d = ProcessInfo.processInfo.environment["LIVESPLAT_KERNELS"] { return try String(contentsOfFile: "\(d)/\(name).metal", encoding: .utf8) }
        guard let s = EmbeddedKernels.files[name] else { throw Fail("brak wbudowanego kernela \(name)") }
        return s
    }
}
