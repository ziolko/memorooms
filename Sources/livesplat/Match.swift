// Dopasowanie cech SIFT na GPU (6.11, pierwszy kawałek zastępowania COLMAP-a): dla każdej pary zdjęć pełny przegląd wszystkich par
// deskryptorów - iloczyny skalarne liczb całkowitych (uint8, długość ~512) jak SiftCPUFeatureMatcher z cpu_brute_force_matcher
// (COLMAP domyślnie szuka przybliżenie: faiss IVF, nprobe 8). Dla każdej cechy najlepszy i drugi sąsiad, odległość kątowa acos,
// test ilorazu RATIO, odległość ≤ MAXD, sprawdzenie krzyżowe - progi i kolejność porównań jak FindBestMatchesBruteForce (sift.cc).
// Wejście i wyjście: baza COLMAP-a (descriptors -> matches); weryfikacja geometryczna dalej w COLMAP (geometric_verifier).
import Accelerate
import Foundation
import Metal
import SQLite3

enum Match {
    static let RATIO: Float = 0.8, MAXD: Float = 0.7, NORM2: Float = 512 * 512
    static let TILE = 64                                                      // wiersze A na grupę wątków (8 grup SIMD po 8)

    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    // początek i liczba deskryptorów A, B; początek wyników wierszy A (na) i częściowych wyników kolumn B (płytki A × nb)
    struct Pair { uint a, na, b, nb, out, part; };
    // Najlepszy (indeks, iloczyn) i drugi iloczyn. Kolejność jak w COLMAP: indeksy rosnąco, zastąpienie tylko przy ostrym >,
    // remis z najlepszym spycha go na drugie miejsce (test ilorazu wtedy odrzuca). Łączenie dwóch wyników: remis -> mniejszy indeks.
    struct T2 { float b, s; int i; };
    inline void take(thread T2& t, float v, int i) { if (v > t.b) { t.s = t.b; t.b = v; t.i = i; } else if (v > t.s) t.s = v; }
    inline T2 merge(T2 x, T2 y) {
        if (y.i >= 0 && (y.b > x.b || (y.b == x.b && (x.i < 0 || y.i < x.i)))) return T2{y.b, max(x.b, y.s), y.i};
        return T2{x.b, max(x.s, y.b), x.i};
    }
    inline T2 shuf(T2 t, ushort m) { return T2{simd_shuffle_xor(t.b, m), simd_shuffle_xor(t.s, m), simd_shuffle_xor(t.i, m)}; }

    // Grupa: 64 wiersze A (uchar4 -> half w pamięci grupy, potem w rejestrach: 8 na grupę SIMD) z całym B w płytkach po 32 kolumny
    // wczytywanych do pamięci grupy. Każda płytka iloczynów służy obu kierunkom: wiersze A zbierają najlepsze kolumny, kolumny B
    // najlepsze wiersze tej grupy (wynik częściowy, łączony w top2c). Wiersze/kolumny poza zdjęciem (zera) pomijane.
    kernel void top2(device const uchar4* D [[buffer(0)]], device const Pair* P [[buffer(1)]], device int* oi [[buffer(2)]],
                     device float2* od [[buffer(3)]], device int* pi [[buffer(4)]], device float2* pd [[buffer(5)]],
                     uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
        const Pair p = P[g.y]; const uint r0 = g.x * 64; if (r0 >= p.na) return;
        threadgroup half S[8][8 * 128], B[32 * 128];                          // S: wiersze A przy wczytaniu, potem iloczyny (float)
        threadgroup float* C = (threadgroup float*)&S[sg][0];
        for (uint i = l; i < 8 * 32; i += 32) {
            uint r = r0 + sg * 8 + i / 32; uchar4 v = r < p.na ? D[(ulong)(p.a + r) * 32 + i % 32] : uchar4(0);
            S[sg][i * 4] = v.x; S[sg][i * 4 + 1] = v.y; S[sg][i * 4 + 2] = v.z; S[sg][i * 4 + 3] = v.w;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 a[16];
        for (uint k = 0; k < 16; k++) simdgroup_load(a[k], &S[sg][k * 8], 128);
        T2 row = {0, 0, -1}; const uint rr = l / 4, cq = (l % 4) * 8, cc = t / 8, cs = t % 8;
        for (uint c0 = 0; c0 < p.nb; c0 += 32) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = t; i < 32 * 32; i += 256) {
                uint r = c0 + i / 32; uchar4 v = r < p.nb ? D[(ulong)(p.b + r) * 32 + i % 32] : uchar4(0);
                B[i * 4] = v.x; B[i * 4 + 1] = v.y; B[i * 4 + 2] = v.z; B[i * 4 + 3] = v.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 acc[4];
            for (uint j = 0; j < 4; j++) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
            for (uint k = 0; k < 16; k++)
                for (uint j = 0; j < 4; j++) {
                    simdgroup_half8x8 b; simdgroup_load(b, B + j * 8 * 128 + k * 8, 128, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[j], a[k], b, acc[j]);
                }
            for (uint j = 0; j < 4; j++) simdgroup_store(acc[j], C + j * 8, 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = cq; c < cq + 8; c++) take(row, C[rr * 32 + c], int(c0 + c));
            // kolumna cc: 8 wątków, każdy 8 wierszy grupy SIMD cs (rosnąco), łączenie przez xor 1, 2, 4
            threadgroup const float* Cs = (threadgroup const float*)&S[cs][0];
            T2 col = {0, 0, -1};
            for (uint r = 0; r < 8; r++) take(col, Cs[r * 32 + cc], int(r0 + cs * 8 + r));
            for (ushort m = 1; m <= 4; m <<= 1) col = merge(col, shuf(col, m));
            if (cs == 0 && c0 + cc < p.nb) { ulong o = p.part + (ulong)g.x * p.nb + c0 + cc; pi[o] = col.i; pd[o] = float2(col.b, col.s); }
        }
        for (ushort m = 1; m <= 2; m <<= 1) row = merge(row, shuf(row, m));   // 4 wątki wiersza
        const uint r = r0 + sg * 8 + rr;
        if (l % 4 == 0 && r < p.na) { oi[p.out + r] = row.i; od[p.out + r] = float2(row.b, row.s); }
    }

    // Kolumny B: łączenie wyników częściowych płytek A po kolei (rosnące wiersze) -> wynik kierunku B -> A za wierszami A.
    kernel void top2c(device const Pair* P [[buffer(0)]], device int* oi [[buffer(1)]], device float2* od [[buffer(2)]],
                      device const int* pi [[buffer(3)]], device const float2* pd [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
        const Pair p = P[g.y]; const uint c = g.x; if (c >= p.nb) return;
        T2 t = {0, 0, -1};
        for (uint k = 0; k * 64 < p.na; k++) { ulong o = p.part + (ulong)k * p.nb + c; t = merge(t, T2{pd[o].x, pd[o].y, pi[o]}); }
        oi[p.out + p.na + c] = t.i; od[p.out + p.na + c] = float2(t.b, t.s);
    }
    """

    /// Baza COLMAP-a: deskryptory wszystkich zdjęć, pary, zapis dopasowań.
    final class DB {
        let db: OpaquePointer
        init(_ path: String) throws {
            var d: OpaquePointer?
            guard sqlite3_open(path, &d) == SQLITE_OK, let d else { throw Fail("baza \(path)") }
            db = d
        }
        deinit { sqlite3_close(db) }

        func exec(_ sql: String) throws {
            guard sqlite3_exec(db, sql, nil, nil, nil) == SQLITE_OK else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(db)))") }
        }

        func rows(_ sql: String, _ f: (OpaquePointer) -> Void) throws {
            var s: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &s, nil) == SQLITE_OK, let s else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(db)))") }
            defer { sqlite3_finalize(s) }
            while sqlite3_step(s) == SQLITE_ROW { f(s) }
        }

        /// Deskryptory: id zdjęcia -> (początek w tablicy, liczba); wszystkie po kolei w jednej tablicy uint8 (128 na cechę).
        func descriptors() throws -> (data: [UInt8], at: [UInt32: (Int, Int)]) {
            var data = [UInt8](), at = [UInt32: (Int, Int)]()
            try rows("SELECT image_id, rows, cols, data FROM descriptors ORDER BY image_id") { s in
                let id = UInt32(sqlite3_column_int64(s, 0)), n = Int(sqlite3_column_int64(s, 1))
                precondition(n == 0 || sqlite3_column_int64(s, 2) == 128, "deskryptory nie SIFT 128")
                at[id] = (data.count / 128, n)
                if n > 0, let b = sqlite3_column_blob(s, 3) { data.append(contentsOf: UnsafeRawBufferPointer(start: b, count: n * 128)) }
            }
            return (data, at)
        }

        /// Cechy (x, y) każdego zdjęcia i nazwy zdjęć.
        func keypoints() throws -> ([UInt32: [(Double, Double)]], [UInt32: String]) {
            var kp = [UInt32: [(Double, Double)]](), names = [UInt32: String]()
            try rows("SELECT image_id, name FROM images") { s in names[UInt32(sqlite3_column_int64(s, 0))] = String(cString: sqlite3_column_text(s, 1)) }
            try rows("SELECT image_id, rows, cols, data FROM keypoints") { s in
                let id = UInt32(sqlite3_column_int64(s, 0)), n = Int(sqlite3_column_int64(s, 1)), c = Int(sqlite3_column_int64(s, 2))
                var v = [(Double, Double)](); v.reserveCapacity(n)
                if n > 0, let b = sqlite3_column_blob(s, 3) { let f = b.assumingMemoryBound(to: Float.self); for i in 0..<n { v.append((Double(f[c * i]), Double(f[c * i + 1]))) } }
                kp[id] = v
            }
            for id in names.keys where kp[id] == nil { kp[id] = [] }
            return (kp, names)
        }
        /// Jedyna kamera bazy: wymiary, parametry (OPENCV: 8), flaga znanej ogniskowej.
        func camera() throws -> (w: Int, h: Int, params: [Double], prior: Bool) {
            var out: (Int, Int, [Double], Bool)? = nil
            try rows("SELECT model, width, height, params, prior_focal_length FROM cameras") { s in
                let n = Int(sqlite3_column_bytes(s, 3)) / 8, p = sqlite3_column_blob(s, 3)!.assumingMemoryBound(to: Double.self)
                precondition(sqlite3_column_int64(s, 0) == 4 && n == 8, "kamera nie OPENCV")
                out = (Int(sqlite3_column_int64(s, 1)), Int(sqlite3_column_int64(s, 2)), (0..<8).map { p[$0] }, sqlite3_column_int64(s, 4) != 0)
            }
            guard let o = out else { throw Fail("baza bez kamery") }
            return o
        }
        func updateCamera(_ lens: Geom.Lens, prior: Bool = true) throws {
            var s: OpaquePointer?
            guard sqlite3_prepare_v2(db, "UPDATE cameras SET params = ?, prior_focal_length = ?", -1, &s, nil) == SQLITE_OK else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(db)))") }
            defer { sqlite3_finalize(s) }
            lens.K.withUnsafeBytes { _ = sqlite3_bind_blob(s, 1, $0.baseAddress, Int32($0.count), unsafeBitCast(-1, to: sqlite3_destructor_type.self)) }
            sqlite3_bind_int64(s, 2, prior ? 1 : 0)
            guard sqlite3_step(s) == SQLITE_DONE else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(db)))") }
        }
        /// Zapis geometrii par (zastępuje tabelę two_view_geometries): inliery, konfiguracja, F/E/H wierszowo, qvec (w, x, y, z), tvec.
        func writeGeometries(_ pairs: [Mapper.Pair]) throws {
            try exec("DELETE FROM two_view_geometries; BEGIN")
            var s: OpaquePointer?
            guard sqlite3_prepare_v2(db, "INSERT INTO two_view_geometries (pair_id, rows, cols, data, config, F, E, H, qvec, tvec) VALUES (?, ?, 2, ?, ?, ?, ?, ?, ?, ?)", -1, &s, nil) == SQLITE_OK else {
                throw Fail("sqlite: \(String(cString: sqlite3_errmsg(db)))")
            }
            defer { sqlite3_finalize(s) }
            let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
            func blob(_ i: Int32, _ v: [Double]?) { if let v { v.withUnsafeBytes { _ = sqlite3_bind_blob(s, i, $0.baseAddress, Int32($0.count), transient) } } else { sqlite3_bind_null(s, i) } }
            for p in pairs {
                var u = [UInt32](); u.reserveCapacity(2 * p.g.inliers.count); for (x, y) in p.g.inliers { u.append(x); u.append(y) }
                sqlite3_bind_int64(s, 1, DB.pairId(p.a, p.b)); sqlite3_bind_int64(s, 2, Int64(p.g.inliers.count))
                u.withUnsafeBytes { _ = sqlite3_bind_blob(s, 3, $0.baseAddress, Int32($0.count), transient) }
                sqlite3_bind_int64(s, 4, Int64(p.g.config.rawValue))
                blob(5, p.g.F); blob(6, p.g.E); blob(7, p.g.H)
                blob(8, p.g.R.map { BA.quat($0) }); blob(9, p.g.t.map { [$0.0, $0.1, $0.2] })
                guard sqlite3_step(s) == SQLITE_DONE else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(db)))") }
                sqlite3_reset(s)
            }
            try exec("COMMIT")
        }

        /// Geometrie par z bazy (np. po COLMAP-owym view_graph_calibrator): konfiguracja, inliery, F/E/H, poza (qvec w,x,y,z; tvec).
        func geometries() throws -> [Mapper.Pair] {
            var r = [Mapper.Pair]()
            try rows("SELECT pair_id, rows, data, config, F, E, H, qvec, tvec FROM two_view_geometries") { s in
                let id = UInt64(sqlite3_column_int64(s, 0)), n = Int(sqlite3_column_int64(s, 1))
                var g = Geom.TVG(); g.config = Geom.Config(rawValue: Int(sqlite3_column_int64(s, 3))) ?? .undefined
                if n > 0, let b = sqlite3_column_blob(s, 2) { let u = b.assumingMemoryBound(to: UInt32.self); for i in 0..<n { g.inliers.append((u[2 * i], u[2 * i + 1])) } }
                func blob(_ c: Int32, _ k: Int) -> [Double]? {
                    guard Int(sqlite3_column_bytes(s, c)) == 8 * k, let b = sqlite3_column_blob(s, c) else { return nil }
                    let d = b.assumingMemoryBound(to: Double.self); return (0..<k).map { d[$0] }
                }
                g.F = blob(4, 9); g.E = blob(5, 9); g.H = blob(6, 9)
                if let q = blob(7, 4), let tv = blob(8, 3) {
                    let w = q[0], x = q[1], y = q[2], z = q[3]
                    g.R = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
                    g.t = (tv[0], tv[1], tv[2])
                }
                r.append(Mapper.Pair(a: UInt32(id / DB.MAXIMG), b: UInt32(id % DB.MAXIMG), matches: [], g: g))
            }
            return r
        }

        /// Nowa baza w układzie COLMAP 4.2 (schemat jak database_sqlite.cc): jedna kamera OPENCV, zdjęcia w podanej kolejności (id od 1),
        /// jeden rig z kamerą, klatka na zdjęcie (frame_id = image_id).
        static func create(_ path: String, w: Int, h: Int, params: [Double], prior: Bool, names: [String]) throws {
            if FileManager.default.fileExists(atPath: path) { try FileManager.default.removeItem(atPath: path) }
            let d = try DB(path)
            try d.exec("""
            CREATE TABLE rigs (rig_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, ref_sensor_id INTEGER NOT NULL, ref_sensor_type INTEGER NOT NULL);
            CREATE TABLE rig_sensors (rig_id INTEGER NOT NULL, sensor_id INTEGER NOT NULL, sensor_type INTEGER NOT NULL, sensor_from_rig BLOB, FOREIGN KEY(rig_id) REFERENCES rigs(rig_id) ON DELETE CASCADE);
            CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, model INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, params BLOB, prior_focal_length INTEGER NOT NULL);
            CREATE TABLE frames (frame_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, rig_id INTEGER NOT NULL, FOREIGN KEY(rig_id) REFERENCES rigs(rig_id) ON DELETE CASCADE);
            CREATE TABLE frame_data (frame_id INTEGER NOT NULL, data_id INTEGER NOT NULL, sensor_id INTEGER NOT NULL, sensor_type INTEGER NOT NULL, FOREIGN KEY(frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE);
            CREATE TABLE images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, name TEXT NOT NULL UNIQUE, camera_id INTEGER NOT NULL, CONSTRAINT image_id_check CHECK(image_id >= 0 and image_id < 2147483647), FOREIGN KEY(camera_id) REFERENCES cameras(camera_id));
            CREATE TABLE pose_priors (pose_prior_id INTEGER PRIMARY KEY NOT NULL, corr_data_id INTEGER NOT NULL, corr_sensor_id INTEGER NOT NULL, corr_sensor_type INTEGER NOT NULL, position BLOB, position_covariance BLOB, gravity BLOB, coordinate_system INTEGER NOT NULL);
            CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB, FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE);
            CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY NOT NULL, type INTEGER NOT NULL, rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB, FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE);
            CREATE TABLE matches (pair_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB);
            CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL, cols INTEGER NOT NULL, data BLOB, config INTEGER NOT NULL, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB, camera1 BLOB, camera2 BLOB);
            CREATE UNIQUE INDEX rig_ref_sensor_assignment ON rigs(ref_sensor_id, ref_sensor_type);
            CREATE UNIQUE INDEX rig_sensor_assignment ON rig_sensors(sensor_id, sensor_type);
            CREATE UNIQUE INDEX frame_sensor_assignment ON frame_data(data_id, sensor_type);
            CREATE UNIQUE INDEX index_name ON images(name);
            CREATE UNIQUE INDEX pose_prior_data_assignment ON pose_priors(corr_data_id, corr_sensor_id, corr_sensor_type);
            BEGIN
            """)
            var s: OpaquePointer?
            guard sqlite3_prepare_v2(d.db, "INSERT INTO cameras (camera_id, model, width, height, params, prior_focal_length) VALUES (1, 4, ?, ?, ?, ?)", -1, &s, nil) == SQLITE_OK else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(d.db)))") }
            let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
            sqlite3_bind_int64(s, 1, Int64(w)); sqlite3_bind_int64(s, 2, Int64(h))
            params.withUnsafeBytes { _ = sqlite3_bind_blob(s, 3, $0.baseAddress, Int32($0.count), transient) }; sqlite3_bind_int64(s, 4, prior ? 1 : 0)
            guard sqlite3_step(s) == SQLITE_DONE else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(d.db)))") }; sqlite3_finalize(s)
            try d.exec("INSERT INTO rigs (rig_id, ref_sensor_id, ref_sensor_type) VALUES (1, 1, 0)")
            guard sqlite3_prepare_v2(d.db, "INSERT INTO images (image_id, name, camera_id) VALUES (?, ?, 1)", -1, &s, nil) == SQLITE_OK else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(d.db)))") }
            for (i, n) in names.enumerated() {
                sqlite3_bind_int64(s, 1, Int64(i + 1)); sqlite3_bind_text(s, 2, n, -1, transient)
                guard sqlite3_step(s) == SQLITE_DONE else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(d.db)))") }; sqlite3_reset(s)
                try d.exec("INSERT INTO frames (frame_id, rig_id) VALUES (\(i + 1), 1); INSERT INTO frame_data (frame_id, data_id, sensor_id, sensor_type) VALUES (\(i + 1), \(i + 1), 1, 0)")
            }
            sqlite3_finalize(s)
            try d.exec("COMMIT")
        }

        static let MAXIMG: UInt64 = 2147483647                                // kMaxNumImages (util/types.h)
        static func pairId(_ a: UInt32, _ b: UInt32) -> Int64 { Int64(a > b ? MAXIMG * UInt64(b) + UInt64(a) : MAXIMG * UInt64(a) + UInt64(b)) }

        /// Pary z tabeli matches (zapisanej przez COLMAP) i ich dopasowania (indeksy cech: mniejsze id zdjęcia pierwsze).
        func matches() throws -> [(UInt32, UInt32, [(UInt32, UInt32)])] {
            var r = [(UInt32, UInt32, [(UInt32, UInt32)])]()
            try rows("SELECT pair_id, rows, data FROM matches") { s in
                let id = UInt64(sqlite3_column_int64(s, 0)), n = Int(sqlite3_column_int64(s, 1))
                var m = [(UInt32, UInt32)](); m.reserveCapacity(n)
                if n > 0, let b = sqlite3_column_blob(s, 2) {
                    let u = b.assumingMemoryBound(to: UInt32.self); for i in 0..<n { m.append((u[2 * i], u[2 * i + 1])) }
                }
                r.append((UInt32(id / DB.MAXIMG), UInt32(id % DB.MAXIMG), m))
            }
            return r
        }

        /// Zapis dopasowań (zastępuje istniejące dla tych par); id1 < id2.
        func write(_ ms: [(UInt32, UInt32, [(UInt32, UInt32)])]) throws {
            try exec("BEGIN")
            var s: OpaquePointer?
            guard sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO matches (pair_id, rows, cols, data) VALUES (?, ?, 2, ?)", -1, &s, nil) == SQLITE_OK else {
                throw Fail("sqlite: \(String(cString: sqlite3_errmsg(db)))")
            }
            defer { sqlite3_finalize(s) }
            for (a, b, m) in ms {
                precondition(a < b)
                var u = [UInt32](); u.reserveCapacity(2 * m.count); for (x, y) in m { u.append(x); u.append(y) }
                sqlite3_bind_int64(s, 1, DB.pairId(a, b)); sqlite3_bind_int64(s, 2, Int64(m.count))
                u.withUnsafeBytes { _ = sqlite3_bind_blob(s, 3, $0.baseAddress, Int32($0.count), unsafeBitCast(-1, to: sqlite3_destructor_type.self)) }
                guard sqlite3_step(s) == SQLITE_DONE else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(db)))") }
                sqlite3_reset(s)
            }
            try exec("COMMIT")
        }
    }

    /// Pary zdjęć jak colmap sequential_matcher (SEQ sąsiadów kwadratowo: +1, +2, +4, … w kolejności nazw) + pętle: co LOOP-te zdjęcie
    /// 50 najpodobniejszych z drzewa słów (colmap vocab_tree_retriever, te same ustawienia co loop_detection). Pary (mniejsze id, większe).
    static func pairs(db path: String, seq: Int, loop: Int, log: String, gpuLoops: Bool = true) throws -> [(UInt32, UInt32)] {
        let d = try DB("file:\(path)?immutable=1")
        var im = [(UInt32, String)]()
        try d.rows("SELECT image_id, name FROM images") { s in im.append((UInt32(sqlite3_column_int64(s, 0)), String(cString: sqlite3_column_text(s, 1)))) }
        im.sort { $0.1 < $1.1 }
        var set = Set<UInt64>(), out = [(UInt32, UInt32)]()
        func add(_ a: UInt32, _ b: UInt32) {
            if a == b { return }
            let (x, y) = a < b ? (a, b) : (b, a)
            if set.insert(UInt64(x) << 32 | UInt64(y)).inserted { out.append((x, y)) }
        }
        for i in im.indices { for k in 0..<seq { let j = i + (1 << k); if j >= im.count { break }; add(im[i].0, im[j].0) } }
        let nseq = out.count
        if loop > 0 && gpuLoops {
            for (a, b) in try loopsGPU(d, im.map { $0.0 }, period: loop) { add(a, b) }
        } else if loop > 0 {
            let cache = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache/colmap").path
            guard let vt = try FileManager.default.contentsOfDirectory(atPath: cache).first(where: { $0.hasSuffix("vocab_tree_faiss_flickr100K_words256K.bin") }) else {
                throw Fail("brak drzewa słów w \(cache)")
            }
            let q = NSTemporaryDirectory() + "livesplat_query_\(getpid()).txt"
            try stride(from: 0, to: im.count, by: loop).map { im[$0].1 }.joined(separator: "\n").write(toFile: q, atomically: true, encoding: .utf8)
            defer { try? FileManager.default.removeItem(atPath: q) }
            let p = Process(); p.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/colmap")
            p.arguments = ["vocab_tree_retriever", "--database_path", path, "--vocab_tree_path", "\(cache)/\(vt)", "--query_image_list_path", q,
                           "--num_images", "50", "--num_neighbors", "1", "--num_checks", "64"]
            let pipe = Pipe(); p.standardError = pipe; p.standardOutput = pipe
            try p.run(); let data = pipe.fileHandleForReading.readDataToEndOfFile(); p.waitUntilExit()
            try? data.write(to: URL(fileURLWithPath: log))
            guard p.terminationStatus == 0 else { throw Fail("colmap vocab_tree_retriever (zob. \(log))") }
            let byName = Dictionary(uniqueKeysWithValues: im.map { ($0.1, $0.0) })
            var cur: UInt32? = nil
            for line in String(decoding: data, as: UTF8.self).split(separator: "\n") {
                if let r = line.range(of: "Querying for image ") { cur = byName[String(line[r.upperBound...].split(separator: " [").first ?? "")] }
                else if let cur, let r = line.range(of: "image_id="), let id = UInt32(line[r.upperBound...].prefix { $0.isNumber }) { add(cur, id) }
            }
        }
        print("pary: \(nseq) kolejnych + \(out.count - nseq) z pętli = \(out.count)")
        return out
    }

    static let LOOP_FEAT = 512, LOOP_N = 50

    /// Pętle na GPU (zamiast drzewa słów): co period-te zdjęcie (w kolejności nazw) dopasowane do wszystkich pozostałych na LOOP_FEAT
    /// cechach o największej skali (jak ExtractTopScaleFeatures); LOOP_N zdjęć z największą liczbą dopasowań -> pary.
    static func loopsGPU(_ d: DB, _ order: [UInt32], period: Int) throws -> [(UInt32, UInt32)] {
        var scale = [UInt32: [Float]]()
        try d.rows("SELECT image_id, rows, cols, data FROM keypoints") { s in
            let id = UInt32(sqlite3_column_int64(s, 0)), n = Int(sqlite3_column_int64(s, 1)), c = Int(sqlite3_column_int64(s, 2))
            var v = [Float](repeating: 0, count: n)
            if n > 0, c == 6, let b = sqlite3_column_blob(s, 3) {
                let f = b.assumingMemoryBound(to: Float.self)
                for i in 0..<n { let a11 = f[6 * i + 2], a12 = f[6 * i + 3], a21 = f[6 * i + 4], a22 = f[6 * i + 5]
                    v[i] = ((a11 * a11 + a21 * a21).squareRoot() + (a12 * a12 + a22 * a22).squareRoot()) / 2 }
            }
            scale[id] = v
        }
        let (full, at) = try d.descriptors()
        var sub = [UInt8](), sat = [UInt32: (Int, Int)]()
        for id in order {
            let (o, n) = at[id]!, sc = scale[id] ?? []
            let pick = n <= LOOP_FEAT ? Array(0..<n) : Array((0..<n).sorted { sc[$0] > sc[$1] || (sc[$0] == sc[$1] && $0 < $1) }.prefix(LOOP_FEAT))
            sat[id] = (sub.count / 128, pick.count)
            for i in pick { sub.append(contentsOf: full[((o + i) * 128)..<((o + i + 1) * 128)]) }
        }
        let queries = stride(from: 0, to: order.count, by: period).map { order[$0] }
        var qp = [(UInt32, UInt32)](); qp.reserveCapacity(queries.count * order.count)
        for q in queries { for j in order where j != q { qp.append((q, j)) } }
        let t = Date()
        let m = try run(sub, sat, qp)
        var out = [(UInt32, UInt32)]()
        for (k, q) in queries.enumerated() {
            let base = k * (order.count - 1)
            let best = (0..<(order.count - 1)).sorted { m[base + $0].count > m[base + $1].count || (m[base + $0].count == m[base + $1].count && $0 < $1) }.prefix(LOOP_N)
            for j in best where m[base + j].count > 0 { out.append((q, qp[base + j].1)) }
        }
        print(String(format: "pętle GPU: %d zapytań × %d zdjęć po %d cech, %.1f s -> %d par", queries.count, order.count - 1, LOOP_FEAT, Date().timeIntervalSince(t), out.count))
        return out
    }

    /// Wynik jednego kierunku dla cechy: najlepszy indeks, najlepszy i drugi iloczyn.
    typealias Top2 = (i: Int32, b: Float, s: Float)

    /// Wybór najlepszego dopasowania jak FindBestMatchesOneWayBruteForce: odległość acos(iloczyn / 512²) ≤ MAXD, test ilorazu (>= odrzuca).
    @inline(__always) static func pass(_ t: Top2, _ ratio: Float) -> Bool {
        if t.i < 0 { return false }
        let d1 = acosf(min(t.b / NORM2, 1)); if d1 > MAXD { return false }
        return d1 < ratio * acosf(min(t.s / NORM2, 1))
    }

    /// Dopasowania z obu kierunków ze sprawdzeniem krzyżowym (check = false: tylko a -> b, jak cross_check 0 w COLMAP).
    static func cross(_ ab: ArraySlice<Top2>, _ ba: ArraySlice<Top2>, ratio: Float = RATIO, check: Bool = true) -> [(UInt32, UInt32)] {
        var m = [(UInt32, UInt32)](); let b0 = ba.startIndex
        for (k, t) in ab.enumerated() where pass(t, ratio) {
            let u = ba[b0 + Int(t.i)]; if !check || (pass(u, ratio) && Int(u.i) == k) { m.append((UInt32(k), UInt32(t.i))) }
        }
        return m
    }

    /// Dopasowanie par zdjęć na GPU (paczki do MAXPART wyników częściowych, oba kierunki w jednym przebiegu); dla każdej pary lista (cecha a, cecha b).
    static func run(_ data: [UInt8], _ at: [UInt32: (Int, Int)], _ pairs: [(UInt32, UInt32)], ratio: Float = RATIO, check: Bool = true,
                    progress: ((Int) -> Void)? = nil) throws -> [[(UInt32, UInt32)]] {
        let gpu = GPU.shared; try gpu.load(src)
        let D = gpu.buf(data), pipe = gpu.pipeline("top2"), pipeC = gpu.pipeline("top2c")
        let MAXPART = 96 << 20                                                // wyniki częściowe kolumn na paczkę (×12 B)
        var out = [[(UInt32, UInt32)]](repeating: [], count: pairs.count)
        var s = 0
        while s < pairs.count { try autoreleasepool {                       // bufory paczki zwalniane od razu (inaczej GB na paczkę)
            var P = [UInt32](), n = 0, part = 0, maxA = 0, maxB = 0, off = [(Int, Int)](), e0 = s   // wyniki: wiersze A, potem kolumny B
            while e0 < pairs.count {
                let (oa, na) = at[pairs[e0].0]!, (ob, nb) = at[pairs[e0].1]!, np = (na + TILE - 1) / TILE * nb
                if e0 > s && part + np > MAXPART { break }
                off.append((n, n + na))
                P += [UInt32(oa), UInt32(na), UInt32(ob), UInt32(nb), UInt32(n), UInt32(part)]; n += na + nb; part += np
                maxA = max(maxA, na); maxB = max(maxB, nb); e0 += 1
            }
            let ps = pairs[s..<e0]
            if maxA == 0 || maxB == 0 { s = e0; progress?(s); return }          // puste zdjęcia: brak dopasowań
            let PB = gpu.buf(P), OI = gpu.zeros(4 * n), OD = gpu.zeros(8 * n), PI = gpu.zeros(4 * part), PD = gpu.zeros(8 * part)
            let c = gpu.q.makeCommandBuffer()!, e = c.makeComputeCommandEncoder()!
            e.setComputePipelineState(pipe)
            for (i, b) in [D, PB, OI, OD, PI, PD].enumerated() { e.setBuffer(b, offset: 0, index: i) }
            e.dispatchThreadgroups(MTLSize(width: (maxA + TILE - 1) / TILE, height: ps.count, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e.setComputePipelineState(pipeC)
            for (i, b) in [PB, OI, OD, PI, PD].enumerated() { e.setBuffer(b, offset: 0, index: i) }
            e.dispatchThreads(MTLSize(width: maxB, height: ps.count, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e.endEncoding(); c.commit(); c.waitUntilCompleted()
            if let err = c.error { throw Fail("GPU: \(err)") }
            gpu.kernelTime["top2", default: 0] += c.gpuEndTime - c.gpuStartTime
            let oi = OI.contents().assumingMemoryBound(to: Int32.self), od = OD.contents().assumingMemoryBound(to: Float.self)
            let T = (0..<n).map { Top2(oi[$0], od[2 * $0], od[2 * $0 + 1]) }
            DispatchQueue.concurrentPerform(iterations: ps.count) { j in
                let (x, y) = off[j], (_, na) = at[ps[ps.startIndex + j].0]!, (_, nb) = at[ps[ps.startIndex + j].1]!
                precondition(y - x == na)
                let m = cross(T[x..<y], T[y..<(y + nb)], ratio: ratio, check: check)
                out[s + j] = m
            }
            s = e0; progress?(s)
        } }
        return out
    }

    /// Wzorzec na CPU (Accelerate, float: iloczyny liczb całkowitych < 2^24 dokładne) - sprawdzian kernela.
    static func reference(_ data: [UInt8], _ a: (Int, Int), _ b: (Int, Int), ratio: Float = RATIO, check: Bool = true) -> [(UInt32, UInt32)] {
        if a.1 == 0 || b.1 == 0 { return [] }
        let fa = data[(a.0 * 128)..<((a.0 + a.1) * 128)].map(Float.init), fb = data[(b.0 * 128)..<((b.0 + b.1) * 128)].map(Float.init)
        var dots = [Float](repeating: 0, count: a.1 * b.1)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(a.1), Int32(b.1), 128, 1, fa, 128, fb, 128, 0, &dots, Int32(b.1))
        func one(_ n: Int, _ m: Int, _ v: (Int, Int) -> Float) -> [Top2] {
            (0..<n).map { i in
                var b1: Float = 0, s1: Float = 0, i1: Int32 = -1
                for j in 0..<m { let x = v(i, j); if x > b1 { s1 = b1; b1 = x; i1 = Int32(j) } else if x > s1 { s1 = x } }
                return (i1, b1, s1)
            }
        }
        let ab = one(a.1, b.1) { dots[$0 * b.1 + $1] }, ba = one(b.1, a.1) { dots[$1 * b.1 + $0] }
        return cross(ab[...], ba[...], ratio: ratio, check: check)
    }

    /// Sprawdzian na bazie COLMAP-a (tylko odczyt): pary z jej tabeli matches; zgodność z wzorcem CPU na kilku parach,
    /// porównanie z dopasowaniami COLMAP-a (przybliżone wyszukiwanie) i czas na wszystkich parach.
    static func check(db path: String, limit: Int = .max) throws {
        let d = try DB("file:\(path)?immutable=1")
        var t = Date()
        let (data, at) = try d.descriptors(), cm = Array(try d.matches().prefix(limit))
        print(String(format: "zdjęć %d, cech %d (średnio %.0f), par %d; odczyt %.1f s", at.count, data.count / 128, Double(data.count / 128) / Double(at.count), cm.count, Date().timeIntervalSince(t)))
        let pairs = cm.map { ($0.0, $0.1) }
        t = Date()
        let ours = try run(data, at, pairs) { k in if k % 4096 == 0 { print("  \(k)/\(pairs.count)") } }
        let tg = Date().timeIntervalSince(t)
        print(String(format: "GPU: %.1f s (kernel %.1f s), %.2f ms na parę", tg, GPU.shared.kernelTime["top2"] ?? 0, tg * 1000 / Double(pairs.count)))
        // wzorzec CPU: 8 par rozłożonych po liście
        var same = 0
        for j in stride(from: 0, to: pairs.count, by: max(1, pairs.count / 8)).prefix(8) {
            let r = reference(data, at[pairs[j].0]!, at[pairs[j].1]!), o = ours[j]
            let eq = r.count == o.count && zip(r, o).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
            if eq { same += 1 }
            print("  para \(pairs[j].0)-\(pairs[j].1): wzorzec \(r.count), GPU \(o.count)\(eq ? " (identyczne)" : " RÓŻNE")")
        }
        print("zgodność z wzorcem CPU: \(same)/8 par identycznych")
        // porównanie z COLMAP-em
        var nc = 0, no = 0, both = 0
        for (j, c) in cm.enumerated() {
            let s = Set(c.2.map { UInt64($0.0) << 32 | UInt64($0.1) })
            nc += c.2.count; no += ours[j].count; both += ours[j].reduce(0) { $0 + (s.contains(UInt64($1.0) << 32 | UInt64($1.1)) ? 1 : 0) }
        }
        print(String(format: "dopasowań: COLMAP %d, GPU %d (%.1f %% więcej), wspólnych %d (%.1f %% COLMAP-owych)",
                     nc, no, 100 * (Double(no) / Double(max(nc, 1)) - 1), both, 100 * Double(both) / Double(max(nc, 1))))
    }

    // MARK: sprawdziany (przeniesione z COLMAP feature/sift_test.cc: SiftCPUFeatureMatcher.Nominal, SiftCPUFeatureMatcherFaissVsBruteForce)

    /// Losowe deskryptory jak CreateRandomFeatureDescriptors: 10 losowych wymiarów = 1, normalizacja, uint8 jak FeatureDescriptorsToUnsignedByte.
    static func randomDesc(_ n: Int, _ g: inout SplitMix) -> [[UInt8]] {
        (0..<n).map { _ in
            var v = [Float](repeating: 0, count: 128), d = Array(0..<128)
            for j in 0..<10 { let k = j + Int(g.next() % UInt64(128 - j)); d.swapAt(j, k); v[d[j]] = 1 }
            return u8(v)
        }
    }
    static func u8(_ v: [Float]) -> [UInt8] {
        let n = v.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return v.map { UInt8(max(0, min(255, (512 * $0 / n).rounded()))) }
    }

    /// Pary obrazów (listy deskryptorów) na GPU i we wzorcu CPU; zwraca dopasowania GPU, przerywa przy niezgodności.
    static func both(_ ims: [[[UInt8]]], _ pairs: [(Int, Int)], ratio: Float = RATIO, check: Bool = true) throws -> [[(UInt32, UInt32)]] {
        var data = [UInt8](), at = [UInt32: (Int, Int)]()
        for (k, im) in ims.enumerated() { at[UInt32(k)] = (data.count / 128, im.count); for d in im { data += d } }
        let g = try run(data, at, pairs.map { (UInt32($0.0), UInt32($0.1)) }, ratio: ratio, check: check)
        for (j, (a, b)) in pairs.enumerated() {
            let r = reference(data, at[UInt32(a)]!, at[UInt32(b)]!, ratio: ratio, check: check)
            guard r.count == g[j].count && zip(r, g[j]).allSatisfy({ $0.0 == $1.0 && $0.1 == $1.1 }) else {
                throw Fail("para \(a)-\(b): wzorzec \(r.count), GPU \(g[j].count) dopasowań - różne")
            }
        }
        return g
    }

    /// Krok dopasowania na bazie z cechami: pary, dopasowania GPU -> tabela matches (dotychczasowe matches i two_view_geometries usunięte).
    static func matchDB(_ path: String, log: String, gpuLoops: Bool = true, progress: ((Double) -> Void)? = nil) throws {
        var t = Date()
        let ps = try pairs(db: path, seq: Colmap.SEQ, loop: 5, log: log, gpuLoops: gpuLoops)
        let tp = Date().timeIntervalSince(t); t = Date()
        progress?(0.3)
        let d = try DB(path), (data, at) = try d.descriptors()
        let m = try run(data, at, ps) { k in progress?(0.3 + 0.65 * Double(k) / Double(ps.count)) }
        let tm = Date().timeIntervalSince(t); t = Date()
        try d.exec("DELETE FROM matches; DELETE FROM two_view_geometries;")
        try d.write(zip(ps, m).map { ($0.0.0, $0.0.1, $0.1) })
        print(String(format: "GOTOWE: %d par, %d dopasowań; pary %.0f s, GPU %.0f s, zapis %.0f s", ps.count, m.reduce(0) { $0 + $1.count }, tp, tm, Date().timeIntervalSince(t)))
    }

    /// Sprawdzian par: nasze pary vs pary w tabeli matches bazy (zapisanej przez sequential_matcher z SEQ, pętle co 5).
    static func checkPairs(db path: String, gpu: Bool) throws {
        let ours = try pairs(db: path, seq: Colmap.SEQ, loop: 5, log: NSTemporaryDirectory() + "livesplat_retriever.log", gpuLoops: gpu)
        let theirs = try DB("file:\(path)?immutable=1").matches().map { UInt64($0.0) << 32 | UInt64($0.1) }
        let a = Set(ours.map { UInt64($0.0) << 32 | UInt64($0.1) }), b = Set(theirs)
        print("pary: nasze \(a.count), COLMAP \(b.count), wspólne \(a.intersection(b).count), tylko nasze \(a.subtracting(b).count), tylko COLMAP \(b.subtracting(a).count)")
    }

    static func test() throws {
        var g = SplitMix(0), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("NIE: \(what)") }; ok += 1; print("  ok: \(what)") }
        // Nominal: dwa losowe deskryptory i te same w odwrotnej kolejności; puste zdjęcie
        let d2 = randomDesc(2, &g)
        var m = try both([[], d2, Array(d2.reversed())], [(1, 2), (0, 2), (1, 0), (0, 0)])
        try expect(m[0].count == 2 && m[0][0] == (0, 1) && m[0][1] == (1, 0), "odwrócone deskryptory: (0,1), (1,0)")
        try expect(m[1].isEmpty && m[2].isEmpty && m[3].isEmpty, "puste zdjęcie: brak dopasowań")
        // FaissVsBruteForce: losowe 50 z 50, odwrócone (50), test ilorazu (48 i 49), sprawdzenie krzyżowe (50 i 48)
        let a = randomDesc(50, &g), b = randomDesc(50, &g)
        _ = try both([a, b], [(0, 1)])
        m = try both([a, Array(a.reversed())], [(0, 1)]); try expect(m[0].count == 50, "odwrócone 50: 50 dopasowań")
        m = try both([a, a], [(0, 1)]); try expect(m[0].count == 50, "identyczne 50: 50 dopasowań")
        var c = a; c[49] = c[0]
        c[0][0] = c[0][0] &+ 50; c[0] = u8(c[0].map(Float.init)); c[49][0] = c[49][0] &+ 100; c[49] = u8(c[49].map(Float.init))
        m = try both([Array(a.prefix(49)), c], [(0, 1)], ratio: 0.4); try expect(m[0].count == 48, "iloraz 0.4, 49 z 50 zmienionych: 48 (jest \(m[0].count))")
        m = try both([a, c], [(0, 1)], ratio: 0.6); try expect(m[0].count == 49, "iloraz 0.6, 50 z 50 zmienionych: 49 (jest \(m[0].count))")
        var e = a; e[0] = e[1]
        m = try both([e, a], [(0, 1)], check: false); try expect(m[0].count == 50, "bez sprawdzenia krzyżowego: 50 (jest \(m[0].count))")
        m = try both([e, a], [(0, 1)]); try expect(m[0].count == 48, "ze sprawdzeniem krzyżowym: 48 (jest \(m[0].count))")
        // Duże: wspólny „świat” deskryptorów z szumem, różne liczby cech (nie wielokrotności 32), remisy z duplikatów
        let world = (0..<20000).map { _ in (0..<128).map { _ in Float(g.next() % 1000) / 1000 * (g.next() % 4 == 0 ? 1 : 0.1) } }
        var ims = [[[UInt8]]]()
        for k in 0..<6 {
            let n = [1, 37, 2049, 5001, 8191, 9999][k]
            ims.append((0..<n).map { _ in
                let w = world[Int(g.next() % 20000)]; return u8(w.map { $0 + Float(g.next() % 100) / 2500 })
            })
        }
        ims[4][100] = ims[4][7]                                              // dokładny duplikat (remis)
        let ps = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 2), (3, 3)]
        m = try both(ims, ps)
        try expect(true, "duże losowe (do 9999 cech, \(ps.count) par): GPU = wzorzec CPU, dopasowań \(m.map { $0.count })")
        print("sprawdziany dopasowania: \(ok) ok")
    }
}
