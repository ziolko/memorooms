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
    /// Prawdziwy katalog domowy (w piaskownicy homeDirectoryForCurrentUser to kontener aplikacji).
    static let home: URL = {
        if let pw = getpwuid(getuid()), let d = String(validatingCString: pw.pointee.pw_dir) { return URL(fileURLWithPath: d) }
        return FileManager.default.homeDirectoryForCurrentUser
    }()
    /// Ścieżka zapisana w place.json / video.json, ale folder miejsca się przeniósł (10.11: piaskownica przenosi Application Support
    /// do kontenera aplikacji): ta sama ścieżka względem folderu miejsca D.
    static func relocate(_ p: String, D: String) -> String {
        if FileManager.default.fileExists(atPath: p) { return p }
        let key = "/" + (D as NSString).lastPathComponent + "/"
        guard let r = p.range(of: key, options: .backwards) else { return p }
        let q = D + "/" + p[r.upperBound...]
        return FileManager.default.fileExists(atPath: q) ? q : p
    }
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().path
    static func find(_ env: String, _ rel: String) -> String {
        if let e = ProcessInfo.processInfo.environment[env] { return e }
        let cwd = FileManager.default.currentDirectoryPath + "/" + rel
        return FileManager.default.fileExists(atPath: cwd) ? cwd : root + "/" + rel
    }
    /// Modele: LIVESPLAT_MODELS, katalog projektu (wersja deweloperska, jeśli istnieje), inaczej ~/Library/Application Support/Memorooms/Models
    /// (pobierane przy pierwszym przebiegu, ModelStore.swift).
    static var models: String {
        let p = find("LIVESPLAT_MODELS", "mac/models")
        if ProcessInfo.processInfo.environment["LIVESPLAT_MODELS"] != nil || FileManager.default.fileExists(atPath: p) { return p }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Memorooms/Models").path
    }
    /// Źródło kernela (project, raster, util): wbudowane w program; LIVESPLAT_KERNELS=<katalog> - z plików (próby bez przebudowy).
    static func kernel(_ name: String) throws -> String {
        if let d = ProcessInfo.processInfo.environment["LIVESPLAT_KERNELS"] { return try String(contentsOfFile: "\(d)/\(name).metal", encoding: .utf8) }
        guard let s = EmbeddedKernels.files[name] else { throw Fail("brak wbudowanego kernela \(name)") }
        return s
    }
}
