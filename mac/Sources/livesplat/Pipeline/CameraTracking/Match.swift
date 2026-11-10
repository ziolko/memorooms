// SIFT feature matching on the GPU: for every image pair an exhaustive scan of all
// descriptor pairs - integer dot products (uint8, length ~512) like SiftCPUFeatureMatcher with cpu_brute_force_matcher
// (by default COLMAP searches approximately: faiss IVF, nprobe 8). For each feature the best and second neighbor, angular distance acos,
// RATIO test, distance ≤ MAXD, cross-check - thresholds and comparison order as in FindBestMatchesBruteForce (sift.cc).
// Input and output: COLMAP database (descriptors -> matches); geometric verification is a separate step (Geom.swift).
import Accelerate
import Foundation
import Metal
import SQLite3

enum Match {
    static let RATIO: Float = 0.8, MAXD: Float = 0.7, NORM2: Float = 512 * 512
    static let TILE = 64                                                      // rows of A per threadgroup (8 SIMD groups of 8)

    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    // start and count of descriptors A, B; start of A row results (na) and partial B column results (A tiles × nb)
    struct Pair { uint a, na, b, nb, out, part; };
    // Best (index, product) and second product. Order as in COLMAP: indices ascending, replacement only on strict >,
    // a tie with the best pushes it to second place (the ratio test then rejects). Merging two results: tie -> smaller index.
    struct T2 { float b, s; int i; };                                         // best product, second product, index of best
    inline void take(thread T2& t, float v, int i) { if (v > t.b) { t.s = t.b; t.b = v; t.i = i; } else if (v > t.s) t.s = v; }
    inline T2 merge(T2 x, T2 y) {
        if (y.i >= 0 && (y.b > x.b || (y.b == x.b && (x.i < 0 || y.i < x.i)))) return T2{y.b, max(x.b, y.s), y.i};
        return T2{x.b, max(x.s, y.b), x.i};
    }
    inline T2 shuf(T2 t, ushort m) { return T2{simd_shuffle_xor(t.b, m), simd_shuffle_xor(t.s, m), simd_shuffle_xor(t.i, m)}; }

    // Group: 64 rows of A (uchar4 -> half in threadgroup memory, then in registers: 8 per SIMD group) against all of B in tiles of 32 columns
    // loaded into threadgroup memory. Each tile of products serves both directions: A rows collect their best columns, B columns
    // the best rows of this group (a partial result, merged in top2c). Rows/columns beyond the image (zeros) are skipped.
    kernel void top2(device const uchar4* D [[buffer(0)]], device const Pair* P [[buffer(1)]], device int* oi [[buffer(2)]],
                     device float2* od [[buffer(3)]], device int* pi [[buffer(4)]], device float2* pd [[buffer(5)]],
                     uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
        const Pair p = P[g.y]; const uint r0 = g.x * 64; if (r0 >= p.na) return;
        threadgroup half S[8][8 * 128], B[32 * 128];                          // S: A rows during loading, then products (float)
        threadgroup float* C = (threadgroup float*)&S[sg][0];
        for (uint i = l; i < 8 * 32; i += 32) {
            uint r = r0 + sg * 8 + i / 32; uchar4 v = r < p.na ? D[(ulong)(p.a + r) * 32 + i % 32] : uchar4(0);
            S[sg][i * 4] = v.x; S[sg][i * 4 + 1] = v.y; S[sg][i * 4 + 2] = v.z; S[sg][i * 4 + 3] = v.w;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 a[16];
        for (uint k = 0; k < 16; k++) simdgroup_load(a[k], &S[sg][k * 8], 128);
        // row direction: lane l scans row myRow (of this SIMD group's 8) over tile columns rowColBegin..+8 (4 lanes per row);
        // column direction: thread t scans tile column myCol over the 8 rows of SIMD group colGroup (8 threads per column)
        T2 row = {0, 0, -1}; const uint myRow = l / 4, rowColBegin = (l % 4) * 8, myCol = t / 8, colGroup = t % 8;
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
            for (uint c = rowColBegin; c < rowColBegin + 8; c++) take(row, C[myRow * 32 + c], int(c0 + c));
            // column myCol: 8 threads, each 8 rows of SIMD group colGroup (ascending), merged via xor 1, 2, 4
            threadgroup const float* Cs = (threadgroup const float*)&S[colGroup][0];
            T2 col = {0, 0, -1};
            for (uint r = 0; r < 8; r++) take(col, Cs[r * 32 + myCol], int(r0 + colGroup * 8 + r));
            for (ushort m = 1; m <= 4; m <<= 1) col = merge(col, shuf(col, m));
            if (colGroup == 0 && c0 + myCol < p.nb) { ulong o = p.part + (ulong)g.x * p.nb + c0 + myCol; pi[o] = col.i; pd[o] = float2(col.b, col.s); }
        }
        for (ushort m = 1; m <= 2; m <<= 1) row = merge(row, shuf(row, m));   // 4 threads of a row
        const uint r = r0 + sg * 8 + myRow;
        if (l % 4 == 0 && r < p.na) { oi[p.out + r] = row.i; od[p.out + r] = float2(row.b, row.s); }
    }

    // B columns: merging partial results of A tiles in order (ascending rows) -> result of the B -> A direction after the A rows.
    kernel void top2c(device const Pair* P [[buffer(0)]], device int* oi [[buffer(1)]], device float2* od [[buffer(2)]],
                      device const int* pi [[buffer(3)]], device const float2* pd [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
        const Pair p = P[g.y]; const uint c = g.x; if (c >= p.nb) return;
        T2 t = {0, 0, -1};
        for (uint k = 0; k * 64 < p.na; k++) { ulong o = p.part + (ulong)k * p.nb + c; t = merge(t, T2{pd[o].x, pd[o].y, pi[o]}); }
        oi[p.out + p.na + c] = t.i; od[p.out + p.na + c] = float2(t.b, t.s);
    }
    """

    /// COLMAP database: descriptors of all images, pairs, saving matches.
    final class DB {
        let db: OpaquePointer
        init(_ path: String) throws {
            var d: OpaquePointer?
            guard sqlite3_open(path, &d) == SQLITE_OK, let d else { throw Fail("database \(path)") }
            db = d
        }
        deinit { sqlite3_close(db) }

        /// Error with the database's last SQLite message.
        func sqliteError() -> Fail { Fail("sqlite: \(String(cString: sqlite3_errmsg(db)))") }
        /// SQLITE_TRANSIENT: SQLite copies bound blobs/text right away.
        static let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

        func exec(_ sql: String) throws {
            guard sqlite3_exec(db, sql, nil, nil, nil) == SQLITE_OK else { throw sqliteError() }
        }

        func rows(_ sql: String, _ f: (OpaquePointer) -> Void) throws {
            var s: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &s, nil) == SQLITE_OK, let s else { throw sqliteError() }
            defer { sqlite3_finalize(s) }
            while sqlite3_step(s) == SQLITE_ROW { f(s) }
        }

        /// Descriptors: image id -> (start in array, count); all consecutively in one uint8 array (128 per feature).
        func descriptors() throws -> (data: [UInt8], at: [UInt32: (Int, Int)]) {
            var data = [UInt8](), at = [UInt32: (Int, Int)]()
            try rows("SELECT image_id, rows, cols, data FROM descriptors ORDER BY image_id") { s in
                let id = UInt32(sqlite3_column_int64(s, 0)), n = Int(sqlite3_column_int64(s, 1))
                precondition(n == 0 || sqlite3_column_int64(s, 2) == 128, "descriptors are not SIFT 128")
                at[id] = (data.count / 128, n)
                if n > 0, let b = sqlite3_column_blob(s, 3) { data.append(contentsOf: UnsafeRawBufferPointer(start: b, count: n * 128)) }
            }
            return (data, at)
        }

        /// Features (x, y) of every image and image names.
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
        /// The database's only camera: dimensions, parameters (OPENCV: 8), known-focal-length flag.
        func camera() throws -> (w: Int, h: Int, params: [Double], prior: Bool) {
            var out: (Int, Int, [Double], Bool)? = nil
            try rows("SELECT model, width, height, params, prior_focal_length FROM cameras") { s in
                let n = Int(sqlite3_column_bytes(s, 3)) / 8, p = sqlite3_column_blob(s, 3)!.assumingMemoryBound(to: Double.self)
                precondition(sqlite3_column_int64(s, 0) == 4 && n == 8, "camera is not OPENCV")
                out = (Int(sqlite3_column_int64(s, 1)), Int(sqlite3_column_int64(s, 2)), (0..<8).map { p[$0] }, sqlite3_column_int64(s, 4) != 0)
            }
            guard let o = out else { throw Fail("database has no camera") }
            return o
        }
        func updateCamera(_ lens: Geom.Lens, prior: Bool = true) throws {
            var s: OpaquePointer?
            guard sqlite3_prepare_v2(db, "UPDATE cameras SET params = ?, prior_focal_length = ?", -1, &s, nil) == SQLITE_OK else { throw sqliteError() }
            defer { sqlite3_finalize(s) }
            lens.K.withUnsafeBytes { _ = sqlite3_bind_blob(s, 1, $0.baseAddress, Int32($0.count), DB.transient) }
            sqlite3_bind_int64(s, 2, prior ? 1 : 0)
            guard sqlite3_step(s) == SQLITE_DONE else { throw sqliteError() }
        }
        /// Saves pair geometries (replaces the two_view_geometries table): inliers, configuration, F/E/H row-major, qvec (w, x, y, z), tvec.
        func writeGeometries(_ pairs: [Mapper.Pair]) throws {
            try exec("DELETE FROM two_view_geometries; BEGIN")
            var s: OpaquePointer?
            guard sqlite3_prepare_v2(db, "INSERT INTO two_view_geometries (pair_id, rows, cols, data, config, F, E, H, qvec, tvec) VALUES (?, ?, 2, ?, ?, ?, ?, ?, ?, ?)", -1, &s, nil) == SQLITE_OK else {
                throw sqliteError()
            }
            defer { sqlite3_finalize(s) }
            func blob(_ i: Int32, _ v: [Double]?) { if let v { v.withUnsafeBytes { _ = sqlite3_bind_blob(s, i, $0.baseAddress, Int32($0.count), DB.transient) } } else { sqlite3_bind_null(s, i) } }
            for p in pairs {
                var u = [UInt32](); u.reserveCapacity(2 * p.g.inliers.count); for (x, y) in p.g.inliers { u.append(x); u.append(y) }
                sqlite3_bind_int64(s, 1, DB.pairId(p.a, p.b)); sqlite3_bind_int64(s, 2, Int64(p.g.inliers.count))
                u.withUnsafeBytes { _ = sqlite3_bind_blob(s, 3, $0.baseAddress, Int32($0.count), DB.transient) }
                sqlite3_bind_int64(s, 4, Int64(p.g.config.rawValue))
                blob(5, p.g.F); blob(6, p.g.E); blob(7, p.g.H)
                blob(8, p.g.R.map { BA.quat($0) }); blob(9, p.g.t.map { [$0.0, $0.1, $0.2] })
                guard sqlite3_step(s) == SQLITE_DONE else { throw sqliteError() }
                sqlite3_reset(s)
            }
            try exec("COMMIT")
        }

        /// Pair geometries from the database (e.g. after COLMAP's view_graph_calibrator): configuration, inliers, F/E/H, pose (qvec w,x,y,z; tvec).
        func geometries() throws -> [Mapper.Pair] {
            var r = [Mapper.Pair]()
            try rows("SELECT pair_id, rows, data, config, F, E, H, qvec, tvec FROM two_view_geometries") { s in
                let id = UInt64(sqlite3_column_int64(s, 0)), n = Int(sqlite3_column_int64(s, 1))
                var g = Geom.TwoViewGeometry(); g.config = Geom.Config(rawValue: Int(sqlite3_column_int64(s, 3))) ?? .undefined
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

        /// New database in the COLMAP 4.2 layout (schema as in database_sqlite.cc): one OPENCV camera, images in the given order (ids from 1),
        /// one rig with the camera, one frame per image (frame_id = image_id).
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
            guard sqlite3_prepare_v2(d.db, "INSERT INTO cameras (camera_id, model, width, height, params, prior_focal_length) VALUES (1, 4, ?, ?, ?, ?)", -1, &s, nil) == SQLITE_OK else { throw d.sqliteError() }
            sqlite3_bind_int64(s, 1, Int64(w)); sqlite3_bind_int64(s, 2, Int64(h))
            params.withUnsafeBytes { _ = sqlite3_bind_blob(s, 3, $0.baseAddress, Int32($0.count), DB.transient) }; sqlite3_bind_int64(s, 4, prior ? 1 : 0)
            guard sqlite3_step(s) == SQLITE_DONE else { throw d.sqliteError() }; sqlite3_finalize(s)
            try d.exec("INSERT INTO rigs (rig_id, ref_sensor_id, ref_sensor_type) VALUES (1, 1, 0)")
            guard sqlite3_prepare_v2(d.db, "INSERT INTO images (image_id, name, camera_id) VALUES (?, ?, 1)", -1, &s, nil) == SQLITE_OK else { throw d.sqliteError() }
            for (i, n) in names.enumerated() {
                sqlite3_bind_int64(s, 1, Int64(i + 1)); sqlite3_bind_text(s, 2, n, -1, DB.transient)
                guard sqlite3_step(s) == SQLITE_DONE else { throw d.sqliteError() }; sqlite3_reset(s)
                try d.exec("INSERT INTO frames (frame_id, rig_id) VALUES (\(i + 1), 1); INSERT INTO frame_data (frame_id, data_id, sensor_id, sensor_type) VALUES (\(i + 1), \(i + 1), 1, 0)")
            }
            sqlite3_finalize(s)
            try d.exec("COMMIT")
        }

        static let MAXIMG: UInt64 = 2147483647                                // kMaxNumImages (util/types.h)
        static func pairId(_ a: UInt32, _ b: UInt32) -> Int64 { Int64(a > b ? MAXIMG * UInt64(b) + UInt64(a) : MAXIMG * UInt64(a) + UInt64(b)) }

        /// Pairs from the matches table (written by COLMAP) and their matches (feature indices: smaller image id first).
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

        /// Saves matches (replaces existing ones for these pairs); id1 < id2.
        func write(_ ms: [(UInt32, UInt32, [(UInt32, UInt32)])]) throws {
            try exec("BEGIN")
            var s: OpaquePointer?
            guard sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO matches (pair_id, rows, cols, data) VALUES (?, ?, 2, ?)", -1, &s, nil) == SQLITE_OK else {
                throw sqliteError()
            }
            defer { sqlite3_finalize(s) }
            for (a, b, m) in ms {
                precondition(a < b)
                var u = [UInt32](); u.reserveCapacity(2 * m.count); for (x, y) in m { u.append(x); u.append(y) }
                sqlite3_bind_int64(s, 1, DB.pairId(a, b)); sqlite3_bind_int64(s, 2, Int64(m.count))
                u.withUnsafeBytes { _ = sqlite3_bind_blob(s, 3, $0.baseAddress, Int32($0.count), DB.transient) }
                guard sqlite3_step(s) == SQLITE_DONE else { throw sqliteError() }
                sqlite3_reset(s)
            }
            try exec("COMMIT")
        }
    }

    /// Image pairs like colmap sequential_matcher (SEQ neighbors quadratically: +1, +2, +4, … in name order) + GPU loops (loopsGPU) for
    /// every loop-th image. Pairs (smaller id, larger).
    static func pairs(db path: String, seq: Int, loop: Int) throws -> [(UInt32, UInt32)] {
        let d = try DB("file:\(path)?immutable=1")
        var images = [(id: UInt32, name: String)]()
        try d.rows("SELECT image_id, name FROM images") { s in images.append((UInt32(sqlite3_column_int64(s, 0)), String(cString: sqlite3_column_text(s, 1)))) }
        images.sort { $0.name < $1.name }
        var seen = Set<UInt64>(), out = [(UInt32, UInt32)]()
        func add(_ a: UInt32, _ b: UInt32) {
            if a == b { return }
            let (x, y) = a < b ? (a, b) : (b, a)
            if seen.insert(UInt64(x) << 32 | UInt64(y)).inserted { out.append((x, y)) }
        }
        for i in images.indices {
            for k in 0..<seq {
                let j = i + (1 << k)                                          // neighbor at distance 2^k
                if j >= images.count { break }
                add(images[i].id, images[j].id)
            }
        }
        let numSequential = out.count
        if loop > 0 { for (a, b) in try loopsGPU(d, images.map { $0.id }, period: loop) { add(a, b) } }
        print("pairs: \(numSequential) sequential + \(out.count - numSequential) from loops = \(out.count)")
        return out
    }

    static let LOOP_FEAT = 512, LOOP_N = 50

    /// GPU loops (instead of a vocabulary tree): every period-th image (in name order) matched against all others on the LOOP_FEAT
    /// largest-scale features (like ExtractTopScaleFeatures); the LOOP_N images with the most matches -> pairs.
    static func loopsGPU(_ d: DB, _ order: [UInt32], period: Int) throws -> [(UInt32, UInt32)] {
        // feature scale = mean column norm of the affine shape (a11 a12; a21 a22) stored in keypoint columns 2..5
        var scale = [UInt32: [Float]]()
        try d.rows("SELECT image_id, rows, cols, data FROM keypoints") { s in
            let id = UInt32(sqlite3_column_int64(s, 0)), n = Int(sqlite3_column_int64(s, 1)), c = Int(sqlite3_column_int64(s, 2))
            var v = [Float](repeating: 0, count: n)
            if n > 0, c == 6, let b = sqlite3_column_blob(s, 3) {
                let f = b.assumingMemoryBound(to: Float.self)
                for i in 0..<n {
                    let a11 = f[6 * i + 2], a12 = f[6 * i + 3], a21 = f[6 * i + 4], a22 = f[6 * i + 5]
                    v[i] = ((a11 * a11 + a21 * a21).squareRoot() + (a12 * a12 + a22 * a22).squareRoot()) / 2
                }
            }
            scale[id] = v
        }
        // descriptors of the LOOP_FEAT largest-scale features of each image (ties: lower index first)
        let (full, at) = try d.descriptors()
        var subData = [UInt8](), subAt = [UInt32: (Int, Int)]()
        for id in order {
            let (start, n) = at[id]!, sc = scale[id] ?? []
            let largestFirst = { (i: Int, j: Int) in sc[i] > sc[j] || (sc[i] == sc[j] && i < j) }
            let chosen = n <= LOOP_FEAT ? Array(0..<n) : Array((0..<n).sorted(by: largestFirst).prefix(LOOP_FEAT))
            subAt[id] = (subData.count / 128, chosen.count)
            for i in chosen { subData.append(contentsOf: full[((start + i) * 128)..<((start + i + 1) * 128)]) }
        }
        let queries = stride(from: 0, to: order.count, by: period).map { order[$0] }
        var queryPairs = [(UInt32, UInt32)](); queryPairs.reserveCapacity(queries.count * order.count)
        for q in queries { for j in order where j != q { queryPairs.append((q, j)) } }
        let t = Date()
        let matches = try run(subData, subAt, queryPairs)
        var out = [(UInt32, UInt32)]()
        let perQuery = order.count - 1                                        // each query is paired with every other image
        for (k, q) in queries.enumerated() {
            let base = k * perQuery
            @inline(__always) func count(_ j: Int) -> Int { matches[base + j].count }
            let best = (0..<perQuery).sorted { count($0) > count($1) || (count($0) == count($1) && $0 < $1) }.prefix(LOOP_N)
            for j in best where count(j) > 0 { out.append((q, queryPairs[base + j].1)) }
        }
        print(String(format: "GPU loops: %d queries × %d images of %d features, %.1f s -> %d pairs", queries.count, order.count - 1, LOOP_FEAT, Date().timeIntervalSince(t), out.count))
        return out
    }

    /// One-direction result for a feature: best index, best and second product.
    typealias Top2 = (i: Int32, b: Float, s: Float)

    /// Picks the best match like FindBestMatchesOneWayBruteForce: distance acos(product / 512²) ≤ MAXD, ratio test (>= rejects).
    @inline(__always) static func isGoodMatch(_ t: Top2, _ ratio: Float) -> Bool {
        if t.i < 0 { return false }
        let bestDist = acosf(min(t.b / NORM2, 1)); if bestDist > MAXD { return false }
        return bestDist < ratio * acosf(min(t.s / NORM2, 1))
    }

    /// Matches from both directions with cross-check (check = false: only a -> b, like cross_check 0 in COLMAP).
    static func cross(_ ab: ArraySlice<Top2>, _ ba: ArraySlice<Top2>, ratio: Float = RATIO, check: Bool = true) -> [(UInt32, UInt32)] {
        var m = [(UInt32, UInt32)](); let b0 = ba.startIndex
        for (k, t) in ab.enumerated() where isGoodMatch(t, ratio) {
            let back = ba[b0 + Int(t.i)]                                      // best match of b's feature, back in a
            if !check || (isGoodMatch(back, ratio) && Int(back.i) == k) { m.append((UInt32(k), UInt32(t.i))) }
        }
        return m
    }

    /// Matches image pairs on the GPU (batches of up to MAXPART partial results, both directions in one pass); for each pair a list of (feature a, feature b).
    static func run(_ data: [UInt8], _ at: [UInt32: (Int, Int)], _ pairs: [(UInt32, UInt32)], ratio: Float = RATIO, check: Bool = true,
                    progress: ((Int) -> Void)? = nil) throws -> [[(UInt32, UInt32)]] {
        let gpu = GPU.shared; try gpu.load(src)
        let D = gpu.buf(data), pipe = gpu.pipeline("top2"), pipeC = gpu.pipeline("top2c")
        let MAXPART = 96 << 20                                                // partial column results per batch (×12 B)
        var out = [[(UInt32, UInt32)]](repeating: [], count: pairs.count)
        var batchStart = 0
        while batchStart < pairs.count { try autoreleasepool {              // batch buffers released right away (otherwise GBs per batch)
            // per pair: Pair struct for the kernel, results (A rows, then B columns) and partial column results (one row per A tile)
            var pairParams = [UInt32](), numResults = 0, numPartials = 0, maxA = 0, maxB = 0
            var rowResults = [(Int, Int)](), batchEnd = batchStart                // rowResults[j]: range of pair j's A-row results
            while batchEnd < pairs.count {
                let (offA, na) = at[pairs[batchEnd].0]!, (offB, nb) = at[pairs[batchEnd].1]!, pairPartials = (na + TILE - 1) / TILE * nb
                if batchEnd > batchStart && numPartials + pairPartials > MAXPART { break }
                rowResults.append((numResults, numResults + na))
                pairParams += [UInt32(offA), UInt32(na), UInt32(offB), UInt32(nb), UInt32(numResults), UInt32(numPartials)]
                numResults += na + nb; numPartials += pairPartials
                maxA = max(maxA, na); maxB = max(maxB, nb); batchEnd += 1
            }
            let batch = pairs[batchStart..<batchEnd]
            if maxA == 0 || maxB == 0 { batchStart = batchEnd; progress?(batchStart); return }   // empty images: no matches
            let PB = gpu.buf(pairParams), OI = gpu.zeros(4 * numResults), OD = gpu.zeros(8 * numResults)
            let PI = gpu.zeros(4 * numPartials), PD = gpu.zeros(8 * numPartials)
            let cmd = gpu.q.makeCommandBuffer()!, enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pipe)
            for (i, b) in [D, PB, OI, OD, PI, PD].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
            enc.dispatchThreadgroups(MTLSize(width: (maxA + TILE - 1) / TILE, height: batch.count, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(pipeC)
            for (i, b) in [PB, OI, OD, PI, PD].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
            enc.dispatchThreads(MTLSize(width: maxB, height: batch.count, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            if let err = cmd.error { throw Fail("GPU: \(err)") }
            gpu.kernelTime["top2", default: 0] += cmd.gpuEndTime - cmd.gpuStartTime
            let oi = OI.contents().assumingMemoryBound(to: Int32.self), od = OD.contents().assumingMemoryBound(to: Float.self)
            let results = (0..<numResults).map { Top2(oi[$0], od[2 * $0], od[2 * $0 + 1]) }
            DispatchQueue.concurrentPerform(iterations: batch.count) { j in
                let (rowsBegin, rowsEnd) = rowResults[j], (_, na) = at[batch[batch.startIndex + j].0]!, (_, nb) = at[batch[batch.startIndex + j].1]!
                precondition(rowsEnd - rowsBegin == na)
                let m = cross(results[rowsBegin..<rowsEnd], results[rowsEnd..<(rowsEnd + nb)], ratio: ratio, check: check)
                out[batchStart + j] = m
            }
            batchStart = batchEnd; progress?(batchStart)
        } }
        return out
    }

    /// CPU reference (Accelerate, float: integer products < 2^24 are exact) - a check for the kernel.
    static func reference(_ data: [UInt8], _ a: (Int, Int), _ b: (Int, Int), ratio: Float = RATIO, check: Bool = true) -> [(UInt32, UInt32)] {
        if a.1 == 0 || b.1 == 0 { return [] }
        let fa = data[(a.0 * 128)..<((a.0 + a.1) * 128)].map(Float.init), fb = data[(b.0 * 128)..<((b.0 + b.1) * 128)].map(Float.init)
        var dots = [Float](repeating: 0, count: a.1 * b.1)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(a.1), Int32(b.1), 128, 1, fa, 128, fb, 128, 0, &dots, Int32(b.1))
        /// Best and second-best product of each of the n features over m candidates (same tie rules as the kernel's take).
        func top2(_ n: Int, _ m: Int, _ product: (Int, Int) -> Float) -> [Top2] {
            (0..<n).map { i in
                var best: Float = 0, second: Float = 0, bestIdx: Int32 = -1
                for j in 0..<m {
                    let x = product(i, j)
                    if x > best { second = best; best = x; bestIdx = Int32(j) } else if x > second { second = x }
                }
                return (bestIdx, best, second)
            }
        }
        let ab = top2(a.1, b.1) { dots[$0 * b.1 + $1] }, ba = top2(b.1, a.1) { dots[$1 * b.1 + $0] }
        return cross(ab[...], ba[...], ratio: ratio, check: check)
    }

    /// Check on a COLMAP database (read-only): pairs from its matches table; agreement with the CPU reference on a few pairs,
    /// comparison with COLMAP's matches (approximate search) and timing on all pairs.
    static func check(db path: String, limit: Int = .max) throws {
        let d = try DB("file:\(path)?immutable=1")
        var t = Date()
        let (data, at) = try d.descriptors(), cm = Array(try d.matches().prefix(limit))
        print(String(format: "images %d, features %d (avg %.0f), pairs %d; read %.1f s", at.count, data.count / 128, Double(data.count / 128) / Double(at.count), cm.count, Date().timeIntervalSince(t)))
        let pairs = cm.map { ($0.0, $0.1) }
        t = Date()
        let ours = try run(data, at, pairs) { k in if k % 4096 == 0 { print("  \(k)/\(pairs.count)") } }
        let tg = Date().timeIntervalSince(t)
        print(String(format: "GPU: %.1f s (kernel %.1f s), %.2f ms per pair", tg, GPU.shared.kernelTime["top2"] ?? 0, tg * 1000 / Double(pairs.count)))
        // CPU reference: 8 pairs spread across the list
        var same = 0
        for j in stride(from: 0, to: pairs.count, by: max(1, pairs.count / 8)).prefix(8) {
            let r = reference(data, at[pairs[j].0]!, at[pairs[j].1]!), o = ours[j]
            let eq = r.count == o.count && zip(r, o).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
            if eq { same += 1 }
            print("  pair \(pairs[j].0)-\(pairs[j].1): reference \(r.count), GPU \(o.count)\(eq ? " (identical)" : " DIFFERENT")")
        }
        print("agreement with CPU reference: \(same)/8 pairs identical")
        // comparison with COLMAP
        var nc = 0, no = 0, both = 0
        for (j, c) in cm.enumerated() {
            let s = Set(c.2.map { UInt64($0.0) << 32 | UInt64($0.1) })
            nc += c.2.count; no += ours[j].count; both += ours[j].reduce(0) { $0 + (s.contains(UInt64($1.0) << 32 | UInt64($1.1)) ? 1 : 0) }
        }
        print(String(format: "matches: COLMAP %d, GPU %d (%.1f %% more), shared %d (%.1f %% of COLMAP's)",
                     nc, no, 100 * (Double(no) / Double(max(nc, 1)) - 1), both, 100 * Double(both) / Double(max(nc, 1))))
    }

    // MARK: checks (ported from COLMAP feature/sift_test.cc: SiftCPUFeatureMatcher.Nominal, SiftCPUFeatureMatcherFaissVsBruteForce)

    /// Random descriptors like CreateRandomFeatureDescriptors: 10 random dimensions = 1, normalization, uint8 like FeatureDescriptorsToUnsignedByte.
    static func randomDesc(_ n: Int, _ g: inout SplitMix) -> [[UInt8]] {
        (0..<n).map { _ in
            var v = [Float](repeating: 0, count: 128), dims = Array(0..<128)
            for j in 0..<10 { let k = j + Int(g.next() % UInt64(128 - j)); dims.swapAt(j, k); v[dims[j]] = 1 }   // partial Fisher-Yates shuffle
            return u8(v)
        }
    }
    static func u8(_ v: [Float]) -> [UInt8] {
        let n = v.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return v.map { UInt8(max(0, min(255, (512 * $0 / n).rounded()))) }
    }

    /// Image pairs (descriptor lists) on the GPU and in the CPU reference; returns the GPU matches, aborts on mismatch.
    static func both(_ ims: [[[UInt8]]], _ pairs: [(Int, Int)], ratio: Float = RATIO, check: Bool = true) throws -> [[(UInt32, UInt32)]] {
        var data = [UInt8](), at = [UInt32: (Int, Int)]()
        for (k, im) in ims.enumerated() { at[UInt32(k)] = (data.count / 128, im.count); for d in im { data += d } }
        let g = try run(data, at, pairs.map { (UInt32($0.0), UInt32($0.1)) }, ratio: ratio, check: check)
        for (j, (a, b)) in pairs.enumerated() {
            let r = reference(data, at[UInt32(a)]!, at[UInt32(b)]!, ratio: ratio, check: check)
            guard r.count == g[j].count && zip(r, g[j]).allSatisfy({ $0.0 == $1.0 && $0.1 == $1.1 }) else {
                throw Fail("pair \(a)-\(b): reference \(r.count), GPU \(g[j].count) matches - different")
            }
        }
        return g
    }

    /// Matching step on a database with features: pairs, GPU matches -> matches table (existing matches and two_view_geometries are deleted).
    static func matchDB(_ path: String, progress: ((Double) -> Void)? = nil) throws {
        var t = Date()
        let ps = try pairs(db: path, seq: Colmap.SEQ_NEIGHBORS, loop: 5)
        let tp = Date().timeIntervalSince(t); t = Date()
        progress?(0.3)
        let d = try DB(path), (data, at) = try d.descriptors()
        let m = try run(data, at, ps) { k in progress?(0.3 + 0.65 * Double(k) / Double(ps.count)) }
        let tm = Date().timeIntervalSince(t); t = Date()
        try d.exec("DELETE FROM matches; DELETE FROM two_view_geometries;")
        try d.write(zip(ps, m).map { ($0.0.0, $0.0.1, $0.1) })
        print(String(format: "DONE: %d pairs, %d matches; pairs %.0f s, GPU %.0f s, write %.0f s", ps.count, m.reduce(0) { $0 + $1.count }, tp, tm, Date().timeIntervalSince(t)))
    }

    /// Pair check: our pairs vs. the pairs in the database's matches table (written by sequential_matcher with SEQ, loops every 5).
    static func checkPairs(db path: String) throws {
        let ours = try pairs(db: path, seq: Colmap.SEQ_NEIGHBORS, loop: 5)
        let theirs = try DB("file:\(path)?immutable=1").matches().map { UInt64($0.0) << 32 | UInt64($0.1) }
        let a = Set(ours.map { UInt64($0.0) << 32 | UInt64($0.1) }), b = Set(theirs)
        print("pairs: ours \(a.count), COLMAP \(b.count), shared \(a.intersection(b).count), only ours \(a.subtracting(b).count), only COLMAP \(b.subtracting(a).count)")
    }

    static func test() throws {
        var g = SplitMix(0), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("FAILED: \(what)") }; ok += 1; print("  ok: \(what)") }
        // Nominal: two random descriptors and the same ones in reverse order; an empty image
        let d2 = randomDesc(2, &g)
        var m = try both([[], d2, Array(d2.reversed())], [(1, 2), (0, 2), (1, 0), (0, 0)])
        try expect(m[0].count == 2 && m[0][0] == (0, 1) && m[0][1] == (1, 0), "reversed descriptors: (0,1), (1,0)")
        try expect(m[1].isEmpty && m[2].isEmpty && m[3].isEmpty, "empty image: no matches")
        // FaissVsBruteForce: random 50 vs. 50, reversed (50), ratio test (48 and 49), cross-check (50 and 48)
        let a = randomDesc(50, &g), b = randomDesc(50, &g)
        _ = try both([a, b], [(0, 1)])
        m = try both([a, Array(a.reversed())], [(0, 1)]); try expect(m[0].count == 50, "reversed 50: 50 matches")
        m = try both([a, a], [(0, 1)]); try expect(m[0].count == 50, "identical 50: 50 matches")
        var c = a; c[49] = c[0]
        c[0][0] = c[0][0] &+ 50; c[0] = u8(c[0].map(Float.init)); c[49][0] = c[49][0] &+ 100; c[49] = u8(c[49].map(Float.init))
        m = try both([Array(a.prefix(49)), c], [(0, 1)], ratio: 0.4); try expect(m[0].count == 48, "ratio 0.4, 49 of 50 changed: 48 (got \(m[0].count))")
        m = try both([a, c], [(0, 1)], ratio: 0.6); try expect(m[0].count == 49, "ratio 0.6, 50 of 50 changed: 49 (got \(m[0].count))")
        var e = a; e[0] = e[1]
        m = try both([e, a], [(0, 1)], check: false); try expect(m[0].count == 50, "without cross-check: 50 (got \(m[0].count))")
        m = try both([e, a], [(0, 1)]); try expect(m[0].count == 48, "with cross-check: 48 (got \(m[0].count))")
        // Large: a shared “world” of descriptors with noise, varying feature counts (not multiples of 32), ties from duplicates
        let world = (0..<20000).map { _ in (0..<128).map { _ in Float(g.next() % 1000) / 1000 * (g.next() % 4 == 0 ? 1 : 0.1) } }
        var ims = [[[UInt8]]]()
        for k in 0..<6 {
            let n = [1, 37, 2049, 5001, 8191, 9999][k]
            ims.append((0..<n).map { _ in
                let w = world[Int(g.next() % 20000)]; return u8(w.map { $0 + Float(g.next() % 100) / 2500 })
            })
        }
        ims[4][100] = ims[4][7]                                              // exact duplicate (tie)
        let ps = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 2), (3, 3)]
        m = try both(ims, ps)
        try expect(true, "large random (up to 9999 features, \(ps.count) pairs): GPU = CPU reference, matches \(m.map { $0.count })")
        print("matching checks: \(ok) ok")
    }
}
