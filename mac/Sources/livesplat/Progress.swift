// Komunikacja między procesami (10.11): wyłącznie przez dedykowane pliki, nigdy przez logi ani standardowe wyjście (te są tylko dla ludzi
// i mogą mieć dowolną treść):
// - proces kroku -> przebieg: <D>/.steps/<krok>.json - osobny plik każdego kroku (ścieżka w LIVESPLAT_STEP_FILE, ustawia Pipeline): postęp
//   kroku i komunikat błędu (Progress); zostaje po przebiegu (ostatni stan kroku);
// - przebieg -> okno: <D>/status.json (RunStatus): stan przebiegu, stany i czasy kroków, postęp bieżącego kroku, błąd.
// Każdy plik ma dokładnie jeden proces piszący; zapis zawsze atomowy (plik tymczasowy + zamiana), więc czytający nie widzi połowy pliku.
import Foundation

/// Postęp i błąd kroku (proces kroku). Bez LIVESPLAT_STEP_FILE (wiersz poleceń) nic nie robi.
enum Progress {
    struct Step: Codable { var progress: Double? = nil; var error: String? = nil }
    static let file = ProcessInfo.processInfo.environment["LIVESPLAT_STEP_FILE"]
    private static let lock = NSLock()
    nonisolated(unsafe) private static var state = Step(), last = Date.distantPast
    /// Ułamek 0...1 bieżącego kroku (zapis najwyżej co 0,25 s, koniec zawsze).
    static func report(_ f: Double) {
        guard let file else { return }
        lock.withLock {
            state.progress = min(max(f, 0), 1)
            guard state.progress == 1 || Date().timeIntervalSince(last) > 0.25 else { return }
            last = Date(); write(state, file)
        }
    }
    /// Komunikat błędu kroku (main.swift przy wyjątku), dla okna: Details › Problem.
    static func fail(_ message: String) {
        guard let file else { return }
        lock.withLock { state.error = message; write(state, file) }
    }
    static func read(_ path: String) -> Step? { (try? Data(contentsOf: URL(fileURLWithPath: path))).flatMap { try? JSONDecoder().decode(Step.self, from: $0) } }
    private static func write(_ s: Step, _ path: String) { try? JSONEncoder().encode(s).write(to: URL(fileURLWithPath: path), options: .atomic) }
}

/// Stan przebiegu w <D>/status.json: pisze tylko Pipeline.run, czyta okno (Job, RunReport). Czasy zrobionych kroków przechodzą do kolejnych
/// przebiegów (dokończenie pomija je). pid: proces przebiegu - okno pomija plik z poprzedniego przebiegu, zanim nowy go nadpisze.
struct RunStatus: Codable {
    enum State: String, Codable { case running, done, skipped, failed, stopped }
    struct Step: Codable { var state: State; var seconds: Double? = nil }
    var pid: Int32 = 0
    var state = State.running
    var step: String? = nil                                                   // bieżący, przerwany albo nieudany krok
    var progress = 0.0                                                        // ułamek bieżącego kroku
    var steps = [String: Step]()
    var code: Int32? = nil, signal: Int32? = nil, message: String? = nil       // nieudany krok: kod wyjścia albo sygnał, komunikat kroku
    static func path(_ D: String) -> String { "\(D)/status.json" }
    static func load(_ D: String) -> RunStatus? { (try? Data(contentsOf: URL(fileURLWithPath: path(D)))).flatMap { try? JSONDecoder().decode(RunStatus.self, from: $0) } }
    func save(_ D: String) { try? JSONEncoder().encode(self).write(to: URL(fileURLWithPath: RunStatus.path(D)), options: .atomic) }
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
