// Bundle adjustment on the GPU (counterpart of the iterative BA in COLMAP's global_mapper, which on a Mac runs on a single CPU core: Ceres SPARSE_SCHUR).
// Levenberg-Marquardt like Ceres SPARSE_SCHUR: points eliminated in 3×3 blocks, the camera system (pose 6 per image: left-multiplied rotation, translation;
// shared OPENCV lens: fx, fy, k1, k2, p1, p2; principal point fixed) assembled explicitly and solved with sparse Cholesky (Accelerate,
// 6×6 blocks). GPU in float: residuals, Huber weights (scale 1 px, IRLS), Jacobians, costs; CPU in double: Schur complement, factorization,
// back substitution, parameters. Stages like GlobalMapper::IterativeBundleAdjustment: first with fixed rotations, then everything; after each
// pass normalization and rejection of observations with large normalized error. Damping and trust region like Ceres
// (D = diag JᵀJ in [1e-6, 1e32], μ = 1 / radius). Model: COLMAP binary files (cameras, images, points3D, frames; rigs copied).
import Accelerate
import Foundation
import Metal

enum BA {
    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    struct Par { uint nObs, nPt, nCam; float delta, mu; uint rotFixed, huber, jac; };
    constant uint JS = 30;                                                    // per observation: Jc 2×6 | Jp 2×3 | Ji 2×6
    inline uint ut(uint m, uint n) { return m * 6 - m * (m - 1) / 2 + (n - m); }   // upper triangle 6×6 (m <= n) -> 0..20

    // Observation: residual, Huber weight, cost, Jacobians (OPENCV projection as in COLMAP: x, y = X/Z, distortion, f, principal point).
    kernel void lin(device const float* cam [[buffer(0)]], device const float* X [[buffer(1)]], constant float* K [[buffer(2)]],
                    device const uint* oc [[buffer(3)]], device const uint* op [[buffer(4)]], device const float2* ox [[buffer(5)]],
                    device float2* R [[buffer(6)]], device float* W [[buffer(7)]], device float* J [[buffer(8)]],
                    device float* cost [[buffer(9)]], constant Par& P [[buffer(10)]], uint i [[thread_position_in_grid]]) {
        if (i >= P.nObs) return;
        device const float* c = cam + 12 * oc[i]; const uint p = op[i];
        const float3 Xw = float3(X[3 * p], X[3 * p + 1], X[3 * p + 2]);
        const float3 q = float3(c[0] * Xw.x + c[1] * Xw.y + c[2] * Xw.z, c[3] * Xw.x + c[4] * Xw.y + c[5] * Xw.z, c[6] * Xw.x + c[7] * Xw.y + c[8] * Xw.z);
        const float3 Xc = q + float3(c[9], c[10], c[11]);
        device float* j = J + (ulong)JS * i;
        if (Xc.z < 1e-6f) { R[i] = float2(0); W[i] = 0; cost[i] = 0; if (P.jac) for (uint k = 0; k < JS; k++) j[k] = 0; return; }
        const float fx = K[0], fy = K[1], cx = K[2], cy = K[3], k1 = K[4], k2 = K[5], p1 = K[6], p2 = K[7];
        const float invZ = 1 / Xc.z, x = Xc.x * invZ, y = Xc.y * invZ, r2 = x * x + y * y, rad = 1 + k1 * r2 + k2 * r2 * r2;
        const float xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;   // distorted
        const float2 r = float2(fx * xd + cx, fy * yd + cy) - ox[i];
        float sqErr = dot(r, r), w = 1, rho = sqErr;
        if (P.huber && sqErr > P.delta * P.delta) { float n = sqrt(sqErr); w = P.delta / n; rho = 2 * P.delta * n - P.delta * P.delta; }
        R[i] = r; W[i] = w; cost[i] = 0.5f * rho;
        if (!P.jac) return;
        const float dRad = k1 + 2 * k2 * r2;                                  // d(rad)/d(r2)
        // a = d(u, v)/d(x, y) (2×2), then A = a · d(x, y)/d(Xc) (2×3)
        const float a11 = fx * (rad + 2 * x * x * dRad + 2 * p1 * y + 6 * p2 * x), a12 = fx * (2 * x * y * dRad + 2 * p1 * x + 2 * p2 * y);
        const float a21 = fy * (2 * x * y * dRad + 2 * p1 * x + 2 * p2 * y), a22 = fy * (rad + 2 * y * y * dRad + 6 * p1 * y + 2 * p2 * x);
        const float A[6] = {a11 * invZ, a12 * invZ, -(a11 * x + a12 * y) * invZ, a21 * invZ, a22 * invZ, -(a21 * x + a22 * y) * invZ};   // d(u, v)/d(Xc)
        for (uint k = 0; k < 2; k++) {
            const float b0 = A[3 * k], b1 = A[3 * k + 1], b2 = A[3 * k + 2];
            j[6 * k + 0] = P.rotFixed ? 0 : (-b1 * q.z + b2 * q.y);          // left-multiplied rotation: dXc/dω = -[q]×
            j[6 * k + 1] = P.rotFixed ? 0 : (b0 * q.z - b2 * q.x);
            j[6 * k + 2] = P.rotFixed ? 0 : (-b0 * q.y + b1 * q.x);
            j[6 * k + 3] = b0; j[6 * k + 4] = b1; j[6 * k + 5] = b2;
            for (uint m = 0; m < 3; m++) j[12 + 3 * k + m] = b0 * c[m] + b1 * c[3 + m] + b2 * c[6 + m];   // point: A R
        }
        // lens Jacobian, columns: fx, fy, k1, k2, p1, p2
        j[18] = xd; j[19] = 0; j[20] = fx * x * r2; j[21] = fx * x * r2 * r2; j[22] = fx * 2 * x * y; j[23] = fx * (r2 + 2 * x * x);
        j[24] = 0; j[25] = yd; j[26] = fy * y * r2; j[27] = fy * y * r2 * r2; j[28] = fy * (r2 + 2 * y * y); j[29] = fy * 2 * x * y;
    }

    // Predicted cost decrease (IRLS model): ½ w (|r|² - |r + JΔ|²) per observation.
    kernel void mdl(device const float2* R [[buffer(0)]], device const float* W [[buffer(1)]], device const float* J [[buffer(2)]],
                    device const uint* oc [[buffer(3)]], device const uint* op [[buffer(4)]], device const float* x [[buffer(5)]],
                    device const float* dp [[buffer(6)]], device float* out [[buffer(7)]], constant Par& P [[buffer(8)]],
                    uint i [[thread_position_in_grid]]) {
        if (i >= P.nObs) return;
        const float w = W[i]; if (w == 0) { out[i] = 0; return; }
        device const float* j = J + (ulong)JS * i; device const float* camStep = x + 6 * oc[i]; device const float* lensStep = x + 6 * P.nCam;
        device const float* ptStep = dp + 3 * op[i]; const float2 r = R[i]; float newSq = 0;   // newSq = |r + JΔ|²
        for (uint k = 0; k < 2; k++) {
            float u = k == 0 ? r.x : r.y;
            for (uint m = 0; m < 6; m++) u += j[6 * k + m] * camStep[m] + j[18 + 6 * k + m] * lensStep[m];
            u += j[12 + 3 * k] * ptStep[0] + j[13 + 3 * k] * ptStep[1] + j[14 + 3 * k] * ptStep[2];
            newSq += u * u;
        }
        out[i] = 0.5f * w * (dot(r, r) - newSq);
    }
    """

    // MARK: COLMAP model (binary files, raw observations - not undistorted)

    struct Img { var q: [Double]; var t: [Double]; let cam: UInt32; let name: String; var xy: [(Double, Double)]; var pid: [Int64] }
    struct Pt { var X: [Double]; let rgb: [UInt8]; var err: Double; var track: [(UInt32, UInt32)] }
    struct Model {
        var camId: UInt32 = 0, camModel: Int32 = 0, w: UInt64 = 0, h: UInt64 = 0, K = [Double]()
        var images = [UInt32: Img](), points = [Int64: Pt]()
        var frames = Data()                                                   // frames.bin (poses rewritten on save)
    }

    static func load(_ dir: String) throws -> Model {
        var m = Model()
        var r = try Colmap.Reader("\(dir)/cameras.bin")
        let nc = r.get(UInt64.self)
        guard nc == 1 else { throw Fail("BA: expected one camera, got \(nc)") }
        m.camId = r.get(UInt32.self); m.camModel = r.get(Int32.self); m.w = r.get(UInt64.self); m.h = r.get(UInt64.self)
        guard m.camModel == 4 else { throw Fail("BA: expected an OPENCV camera (4), got \(m.camModel)") }
        m.K = (0..<8).map { _ in r.get(Double.self) }
        r = try Colmap.Reader("\(dir)/images.bin")
        for _ in 0..<r.get(UInt64.self) {
            let id = r.get(UInt32.self), q = (0..<4).map { _ in r.get(Double.self) }, t = (0..<3).map { _ in r.get(Double.self) }
            let cam = r.get(UInt32.self), name = r.str(), n = Int(r.get(UInt64.self))
            var xy = [(Double, Double)](), pid = [Int64](); xy.reserveCapacity(n); pid.reserveCapacity(n)
            for _ in 0..<n { xy.append((r.get(Double.self), r.get(Double.self))); pid.append(r.get(Int64.self)) }
            m.images[id] = Img(q: q, t: t, cam: cam, name: name, xy: xy, pid: pid)
        }
        r = try Colmap.Reader("\(dir)/points3D.bin")
        for _ in 0..<r.get(UInt64.self) {
            let id = Int64(r.get(UInt64.self)), X = (0..<3).map { _ in r.get(Double.self) }, rgb = (0..<3).map { _ in r.get(UInt8.self) }
            let err = r.get(Double.self), n = Int(r.get(UInt64.self))
            m.points[id] = Pt(X: X, rgb: rgb, err: err, track: (0..<n).map { _ in (r.get(UInt32.self), r.get(UInt32.self)) })
        }
        m.frames = try Data(contentsOf: URL(fileURLWithPath: "\(dir)/frames.bin"))
        return m
    }

    /// frames.bin for a model built from scratch: one frame per image (frame id = image id, rig 1, sensor = camera 1).
    static func framesData(_ m: Model) -> Data {
        var d = Data(); func put<T>(_ v: T) { withUnsafeBytes(of: v) { d.append(contentsOf: $0) } }
        let ids = m.images.keys.sorted(); put(UInt64(ids.count))
        for id in ids { let im = m.images[id]!
            put(id); put(UInt32(1)); for v in im.q { put(v) }; for v in im.t { put(v) }
            put(UInt32(1)); put(Int32(0)); put(UInt32(im.cam)); put(UInt64(id)) }
        return d
    }
    /// Saves the model; rigs: path of a rigs.bin to copy, or nil (minimal: one rig with camera 1 as the reference sensor).
    static func save(_ m: Model, _ dir: String, rigs: String?) throws {
        let fm = FileManager.default
        try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
        var d = Data()
        func put<T>(_ v: T) { withUnsafeBytes(of: v) { d.append(contentsOf: $0) } }
        put(UInt64(1)); put(m.camId); put(m.camModel); put(m.w); put(m.h); for v in m.K { put(v) }
        try d.write(to: URL(fileURLWithPath: "\(dir)/cameras.bin")); d = Data()
        let ids = m.images.keys.sorted()
        put(UInt64(ids.count))
        for id in ids {
            let im = m.images[id]!
            put(id); for v in im.q { put(v) }; for v in im.t { put(v) }; put(im.cam); d.append(contentsOf: Array(im.name.utf8) + [0])
            put(UInt64(im.xy.count)); for (k, p) in im.xy.enumerated() { put(p.0); put(p.1); put(im.pid[k]) }
        }
        try d.write(to: URL(fileURLWithPath: "\(dir)/images.bin")); d = Data()
        let pids = m.points.keys.sorted()
        put(UInt64(pids.count))
        for id in pids {
            let p = m.points[id]!
            put(UInt64(id)); for v in p.X { put(v) }; for v in p.rgb { put(v) }; put(p.err); put(UInt64(p.track.count))
            for (a, b) in p.track { put(a); put(b) }
        }
        try d.write(to: URL(fileURLWithPath: "\(dir)/points3D.bin")); d = Data()
        // frames.bin: frame pose = image pose (one camera per frame, sensor = frame)
        var frames = m.frames, offset = 0
        func get<T>(_: T.Type) -> T { let v = frames.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: T.self) }; offset += MemoryLayout<T>.size; return v }
        let numFrames = get(UInt64.self)
        for _ in 0..<numFrames {
            _ = get(UInt32.self); _ = get(UInt32.self)                        // frame id, rig id
            let poseOffset = offset; offset += 7 * 8                          // pose: qvec (4) + tvec (3) doubles, patched below
            let numData = get(UInt32.self); var img: UInt32? = nil
            for _ in 0..<numData {
                let sensorType = get(Int32.self); _ = get(UInt32.self); let dataId = get(UInt64.self)
                if sensorType == 0 { img = UInt32(dataId) }                   // camera sensor: data id = image id
            }
            if let img, let im = m.images[img] {
                let v = im.q + im.t
                frames.withUnsafeMutableBytes { b in for k in 0..<7 { b.storeBytes(of: v[k], toByteOffset: poseOffset + 8 * k, as: Double.self) } }
            }
        }
        try frames.write(to: URL(fileURLWithPath: "\(dir)/frames.bin"))
        if let rigs, rigs != "\(dir)/rigs.bin" {
            if fm.fileExists(atPath: "\(dir)/rigs.bin") { try fm.removeItem(atPath: "\(dir)/rigs.bin") }
            try fm.copyItem(atPath: rigs, toPath: "\(dir)/rigs.bin")
        } else if rigs == nil {
            d = Data(); put(UInt64(1)); put(UInt32(1)); put(UInt32(1)); put(Int32(0)); put(UInt32(m.camId))
            try d.write(to: URL(fileURLWithPath: "\(dir)/rigs.bin"))
        }
    }

    // MARK: rotations

    static func rot(_ q: [Double]) -> [Double] {
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot(), w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n
        return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    }
    static func quat(_ R: [Double]) -> [Double] {
        let tr = R[0] + R[4] + R[8]; var q: [Double]
        if tr > 0 { let s = (tr + 1).squareRoot() * 2; q = [0.25 * s, (R[7] - R[5]) / s, (R[2] - R[6]) / s, (R[3] - R[1]) / s] }
        else if R[0] > R[4] && R[0] > R[8] { let s = (1 + R[0] - R[4] - R[8]).squareRoot() * 2; q = [(R[7] - R[5]) / s, 0.25 * s, (R[1] + R[3]) / s, (R[2] + R[6]) / s] }
        else if R[4] > R[8] { let s = (1 + R[4] - R[0] - R[8]).squareRoot() * 2; q = [(R[2] - R[6]) / s, (R[1] + R[3]) / s, 0.25 * s, (R[5] + R[7]) / s] }
        else { let s = (1 + R[8] - R[0] - R[4]).squareRoot() * 2; q = [(R[3] - R[1]) / s, (R[2] + R[6]) / s, (R[5] + R[7]) / s, 0.25 * s] }
        if q[0] < 0 { q = q.map { -$0 } }
        return q
    }
    /// exp(ω) R (left-multiplied rotation, Rodrigues).
    static func leftRot(_ w: [Double], _ R: [Double]) -> [Double] {
        let th = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).squareRoot()
        var E = [1.0, 0, 0, 0, 1, 0, 0, 0, 1]
        if th > 1e-15 {
            let k = w.map { $0 / th }, s = sin(th), c = 1 - cos(th)
            let Kx = [0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0]
            var K2 = [Double](repeating: 0, count: 9)
            for a in 0..<3 { for b in 0..<3 { for m in 0..<3 { K2[3 * a + b] += Kx[3 * a + m] * Kx[3 * m + b] } } }
            for i in 0..<9 { E[i] += s * Kx[i] + c * K2[i] }
        }
        var out = [Double](repeating: 0, count: 9)
        for a in 0..<3 { for b in 0..<3 { for m in 0..<3 { out[3 * a + b] += E[3 * a + m] * R[3 * m + b] } } }
        return out
    }

    // MARK: solving

    struct Opts { var huber = true; var delta: Float = 1; var maxIter = 200; var ftol = 1e-5; var refineK = true }

    /// One LM problem on the current model (points with track >= minTrack; rotations fixed when rotFixed). Modifies the model in place.
    final class Problem {
        let gpu = GPU.shared
        var imgIds = [UInt32](), ptIds = [Int64]()
        var Rd = [Double](), td = [Double](), Xd = [Double](), Kd = [Double]()
        var nObs = 0, nPt = 0, nCam = 0
        var bufOC: MTLBuffer!, bufOP: MTLBuffer!, bufOX: MTLBuffer!, bufPOff: MTLBuffer!, bufPObs: MTLBuffer!, bufCOff: MTLBuffer!
        var bufR: MTLBuffer!, bufW: MTLBuffer!, bufJ: MTLBuffer!, bufCost: MTLBuffer!, bufCam: MTLBuffer!, bufX: MTLBuffer!
        var bufXv: MTLBuffer!, bufDP: MTLBuffer!, bufR0: MTLBuffer!, bufW0: MTLBuffer!
        // CPU copies: image of each observation, CSR offsets of each point's observations, observation indices per point
        var ocH = [UInt32](), pOffH = [UInt32](), pObsH = [UInt32]()
        var Bobs = [Double]()                                                        // Σ w Jcᵀ Jp of observations (6×3), computed once per step
        var colStart = [Int](), rowIdx = [Int32]()

        init(_ m: Model, minTrack: Int) throws {
            try gpu.load(BA.src)
            imgIds = m.images.keys.sorted(); nCam = imgIds.count
            let ci = Dictionary(uniqueKeysWithValues: imgIds.enumerated().map { ($1, $0) })
            for id in imgIds { let im = m.images[id]!; Rd += BA.rot(im.q); td += im.t }
            Kd = m.K
            // observations in point order (ids ascending - reproducible), then a stable bucket sort by image (points ascending within an image)
            var obsCam0 = [UInt32](), obsPt0 = [UInt32](), obsXY0 = [Float]()        // per observation, in point order
            for pid in m.points.keys.sorted() {
                let p = m.points[pid]!; if p.track.count < minTrack { continue }
                let k = UInt32(ptIds.count); ptIds.append(pid); Xd += p.X
                for (img, idx) in p.track {
                    let xy = m.images[img]!.xy[Int(idx)]
                    obsCam0.append(UInt32(ci[img]!)); obsPt0.append(k); obsXY0.append(Float(xy.0)); obsXY0.append(Float(xy.1))
                }
            }
            nPt = ptIds.count; nObs = obsCam0.count
            // CSR offsets: camStart[c]..<camStart[c + 1] = observations of image c (after sorting), likewise ptStart for points
            var camStart = [UInt32](repeating: 0, count: nCam + 1), ptStart = [UInt32](repeating: 0, count: nPt + 1)
            for i in 0..<nObs { camStart[Int(obsCam0[i]) + 1] += 1; ptStart[Int(obsPt0[i]) + 1] += 1 }
            for i in 0..<nCam { camStart[i + 1] += camStart[i] }
            for i in 0..<nPt { ptStart[i + 1] += ptStart[i] }
            // bucket sort by image: obsCam/obsPt/obsXY are the observation arrays used from here on
            var nextCamSlot = Array(camStart.prefix(nCam))
            var obsCam = [UInt32](repeating: 0, count: nObs), obsPt = [UInt32](repeating: 0, count: nObs), obsXY = [Float](repeating: 0, count: 2 * nObs)
            for i in 0..<nObs {
                let c = Int(obsCam0[i]), j = Int(nextCamSlot[c]); nextCamSlot[c] += 1
                obsCam[j] = obsCam0[i]; obsPt[j] = obsPt0[i]; obsXY[2 * j] = obsXY0[2 * i]; obsXY[2 * j + 1] = obsXY0[2 * i + 1]
            }
            // ptObs[ptStart[p]..<ptStart[p + 1]] = indices (into the sorted observations) of point p's observations
            var nextPtSlot = Array(ptStart.prefix(nPt)), ptObs = [UInt32](repeating: 0, count: nObs)
            for j in 0..<nObs { let q = Int(obsPt[j]); ptObs[Int(nextPtSlot[q])] = UInt32(j); nextPtSlot[q] += 1 }
            bufOC = gpu.buf(obsCam); bufOP = gpu.buf(obsPt); bufOX = gpu.buf(obsXY)
            bufPOff = gpu.buf(ptStart); bufPObs = gpu.buf(ptObs); bufCOff = gpu.buf(camStart)
            ocH = obsCam; pOffH = ptStart; pObsH = ptObs
            Bobs = [Double](repeating: 0, count: 18 * nObs)
            bufR = gpu.zeros(8 * nObs); bufW = gpu.zeros(4 * nObs); bufJ = gpu.zeros(4 * 30 * nObs); bufCost = gpu.zeros(4 * nObs)
            bufCam = gpu.zeros(4 * 12 * nCam); bufX = gpu.zeros(4 * 3 * nPt)
            bufXv = gpu.zeros(4 * (6 * nCam + 6)); bufDP = gpu.zeros(4 * 3 * nPt)
            bufR0 = gpu.zeros(8 * nObs); bufW0 = gpu.zeros(4 * nObs)
            // structure of S (6×6 blocks, lower triangle, block columns): column a - rows a, images cf > a sharing a point, lens;
            // parallel over columns (a track may contain the same image twice - then it is the diagonal block, no separate pair)
            var col = [[Int32]](repeating: [], count: nCam)                    // col[a]: images > a sharing a point with a (sorted, unique)
            let T = 16, chunkC = (nCam + T - 1) / T, camStartL = camStart
            col.withUnsafeMutableBufferPointer { cp in obsCam.withUnsafeBufferPointer { oc in obsPt.withUnsafeBufferPointer { op in
            ptStart.withUnsafeBufferPointer { pOff in ptObs.withUnsafeBufferPointer { pO in
                DispatchQueue.concurrentPerform(iterations: T) { t in
                    var others = [Int32]()
                    for a in min(nCam, t * chunkC)..<min(nCam, (t + 1) * chunkC) {
                        others.removeAll(keepingCapacity: true)
                        for o in Int(camStartL[a])..<Int(camStartL[a + 1]) {
                            let q = Int(op[o])
                            for e in Int(pOff[q])..<Int(pOff[q + 1]) { let otherCam = Int32(oc[Int(pO[e])]); if otherCam > Int32(a) { others.append(otherCam) } }
                        }
                        others.sort(); var unique = [Int32](); unique.reserveCapacity(others.count); var last: Int32 = -1
                        for v in others where v != last { unique.append(v); last = v }
                        cp[a] = unique
                    }
                }
            } } } } }
            // block column a: diagonal block, blocks of col[a], lens block (row nCam); last column: the lens diagonal block
            colStart = [0]
            for a in 0..<nCam { rowIdx.append(Int32(a)); rowIdx += col[a]; rowIdx.append(Int32(nCam)); colStart.append(rowIdx.count) }
            rowIdx.append(Int32(nCam)); colStart.append(rowIdx.count)
        }

        /// Kernel parameters (the Par struct of the Metal source).
        func par(mu: Float, rotFixed: Bool, jac: Bool, o: Opts) -> Data {
            var p = [UInt32(nObs), UInt32(nPt), UInt32(nCam)].withUnsafeBytes { Data($0) }
            withUnsafeBytes(of: o.delta) { p.append(contentsOf: $0) }; withUnsafeBytes(of: mu) { p.append(contentsOf: $0) }
            for v in [UInt32(rotFixed ? 1 : 0), UInt32(o.huber ? 1 : 0), UInt32(jac ? 1 : 0)] { withUnsafeBytes(of: v) { p.append(contentsOf: $0) } }
            return p
        }

        func upload(_ R: [Double], _ t: [Double], _ X: [Double]) {
            let c = bufCam.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<nCam { for k in 0..<9 { c[12 * i + k] = Float(R[9 * i + k]) }; for k in 0..<3 { c[12 * i + 9 + k] = Float(t[3 * i + k]) } }
            let x = bufX.contents().assumingMemoryBound(to: Float.self); for i in 0..<(3 * nPt) { x[i] = Float(X[i]) }
        }

        func sum(_ b: MTLBuffer, _ n: Int) -> Double { let p = b.contents().assumingMemoryBound(to: Float.self); var s = 0.0; for i in 0..<n { s += Double(p[i]) }; return s }

        /// Predicted decrease (IRLS model at the linearization point) for the step in bufXv (cameras, lens) and dp (points).
        func predicted(dp: UnsafeMutablePointer<Float>) -> Double {
            gpu.run("mdl", nObs, [bufR0!, bufW0!, bufJ!, bufOC!, bufOP!, bufXv!, bufDP!, bufCost!, par(mu: 0, rotFixed: false, jac: false, o: Opts())])
            return sum(bufCost, nObs)
        }

        func evalCost(_ K: [Double], _ P: Data) -> Double {
            gpu.run("lin", nObs, [bufCam!, bufX!, K.map(Float.init), bufOC!, bufOP!, bufOX!, bufR!, bufW!, bufJ!, bufCost!, P])
            return sum(bufCost, nObs)
        }

        /// Damped Gauss-Newton step like Ceres SPARSE_SCHUR: S = Hcc - Hcp Hpp⁻¹ Hpc and the right-hand side in double on the CPU (Jacobians
        /// from the GPU), sparse Cholesky (Accelerate, 6×6 blocks), points via back substitution. Phase 1 parallel over points (Hpp⁻¹, Hpp⁻¹ g,
        /// Q Hpp⁻¹), phase 2 parallel over image columns (each column block is assembled by one thread; a track with the same image twice yields
        /// both cross terms on its own). Fixed dimensions (mask = false) as identity rows. nil if the factorization failed.
        func directStep(mu: Double, mask: [Bool]) -> (x: [Double], dp: [Double])? {
            let J = bufJ.contents().assumingMemoryBound(to: Float.self), Rb = bufR.contents().assumingMemoryBound(to: Float.self)
            let Wb = bufW.contents().assumingMemoryBound(to: Float.self)
            let nb = rowIdx.count, nv = 6 * nCam + 6, T = 16, tA0 = Date()
            let dampP = { (d: Double) in mu * min(max(d, 1e-6), 1e32) }        // LM damping of a diagonal entry d
            // phase 1: points. Per point p: Hi = Hpp⁻¹ (3×3), Hg = Hpp⁻¹ g, QH = Q Hpp⁻¹ with Q = Σ w Jiᵀ Jp (lens × point, 6×3);
            // okP = Hpp invertible. lensS/lensB: per-task partial sums of the points' contribution to the lens block and right-hand side.
            var Hi = [Double](repeating: 0, count: 9 * nPt), Hg = [Double](repeating: 0, count: 3 * nPt), QH = [Double](repeating: 0, count: 18 * nPt)
            var okP = [Bool](repeating: false, count: nPt), lensS = [Double](repeating: 0, count: 36 * T), lensB = [Double](repeating: 0, count: 6 * T)
            let chunkP = (nPt + T - 1) / T
            Hi.withUnsafeMutableBufferPointer { hip in Hg.withUnsafeMutableBufferPointer { hgp in QH.withUnsafeMutableBufferPointer { qhp in
            okP.withUnsafeMutableBufferPointer { okp in lensS.withUnsafeMutableBufferPointer { lsp in lensB.withUnsafeMutableBufferPointer { lbp in
            pOffH.withUnsafeBufferPointer { pOff in pObsH.withUnsafeBufferPointer { pObs in Bobs.withUnsafeMutableBufferPointer { bb in
                let bob = bb.baseAddress!
                DispatchQueue.concurrentPerform(iterations: T) { t in
                    var H = [Double](repeating: 0, count: 9), g = [Double](repeating: 0, count: 3), Q = [Double](repeating: 0, count: 18)
                    for p in min(nPt, t * chunkP)..<min(nPt, (t + 1) * chunkP) {
                        for k in 0..<9 { H[k] = 0 }; for k in 0..<3 { g[k] = 0 }; for k in 0..<18 { Q[k] = 0 }
                        for e in Int(pOff[p])..<Int(pOff[p + 1]) {
                            let o = Int(pObs[e]), w = Double(Wb[o]), bo = bob + 18 * o
                            for k in 0..<18 { bo[k] = 0 }
                            if w == 0 { continue }
                            let j = J + 30 * o
                            for k in 0..<2 {
                                let r = Double(Rb[2 * o + k]), jp = (Double(j[12 + 3 * k]), Double(j[13 + 3 * k]), Double(j[14 + 3 * k]))
                                g[0] += w * jp.0 * r; g[1] += w * jp.1 * r; g[2] += w * jp.2 * r
                                H[0] += w * jp.0 * jp.0; H[1] += w * jp.0 * jp.1; H[2] += w * jp.0 * jp.2; H[4] += w * jp.1 * jp.1; H[5] += w * jp.1 * jp.2; H[8] += w * jp.2 * jp.2
                                for m in 0..<6 {
                                    let ji = w * Double(j[18 + 6 * k + m]), jc = w * Double(j[6 * k + m])
                                    Q[3 * m] += ji * jp.0; Q[3 * m + 1] += ji * jp.1; Q[3 * m + 2] += ji * jp.2
                                    bo[3 * m] += jc * jp.0; bo[3 * m + 1] += jc * jp.1; bo[3 * m + 2] += jc * jp.2
                                }
                            }
                        }
                        H[3] = H[1]; H[6] = H[2]; H[7] = H[5]
                        for k in 0..<3 { H[4 * k] += dampP(H[4 * k]) }
                        let inv = GP.inv3(H); if inv[0] == 0 && inv[4] == 0 && inv[8] == 0 { continue }
                        for k in 0..<9 { hip[9 * p + k] = inv[k] }
                        for q in 0..<3 { hgp[3 * p + q] = inv[3 * q] * g[0] + inv[3 * q + 1] * g[1] + inv[3 * q + 2] * g[2] }
                        for m in 0..<6 { for q in 0..<3 { qhp[18 * p + 3 * m + q] = Q[3 * m] * inv[q] + Q[3 * m + 1] * inv[3 + q] + Q[3 * m + 2] * inv[6 + q] } }
                        for m in 0..<6 {
                            lbp[6 * t + m] += Q[3 * m] * hgp[3 * p] + Q[3 * m + 1] * hgp[3 * p + 1] + Q[3 * m + 2] * hgp[3 * p + 2]
                            for n in 0..<6 { lsp[36 * t + 6 * n + m] -= qhp[18 * p + 3 * m] * Q[3 * n] + qhp[18 * p + 3 * m + 1] * Q[3 * n + 1] + qhp[18 * p + 3 * m + 2] * Q[3 * n + 2] }
                        }
                        okp[p] = true
                    }
                }
            } } } } } } } } }
            // phase 2: image columns. V: values of the block-sparse S (36 per block, column-major within a block), b: right-hand side,
            // D: diag JᵀJ for damping; lensD/lensB2/lensS2: per-task partial sums for the lens rows.
            var V = [Double](repeating: 0, count: 36 * nb), b = [Double](repeating: 0, count: nv), D = [Double](repeating: 0, count: nv)
            var lensD = [Double](repeating: 0, count: 6 * T), lensB2 = [Double](repeating: 0, count: 6 * T), lensS2 = [Double](repeating: 0, count: 36 * T)
            let chunkC = (nCam + T - 1) / T
            V.withUnsafeMutableBufferPointer { vp in b.withUnsafeMutableBufferPointer { bp in D.withUnsafeMutableBufferPointer { dpp in
            lensD.withUnsafeMutableBufferPointer { ldp in lensB2.withUnsafeMutableBufferPointer { lb2 in lensS2.withUnsafeMutableBufferPointer { ls2 in
            Hi.withUnsafeBufferPointer { hip in Hg.withUnsafeBufferPointer { hgp in QH.withUnsafeBufferPointer { qhp in okP.withUnsafeBufferPointer { okp in
            pOffH.withUnsafeBufferPointer { pOff in pObsH.withUnsafeBufferPointer { pObs in ocH.withUnsafeBufferPointer { oc in
            colStart.withUnsafeBufferPointer { cst in rowIdx.withUnsafeBufferPointer { rix in Bobs.withUnsafeBufferPointer { bb in
                let cOff = bufCOff.contents().assumingMemoryBound(to: UInt32.self), op = bufOP.contents().assumingMemoryBound(to: UInt32.self), bob = bb.baseAddress!
                DispatchQueue.concurrentPerform(iterations: T) { t in
                    var BH = [Double](repeating: 0, count: 18)
                    for a in min(nCam, t * chunkC)..<min(nCam, (t + 1) * chunkC) {
                        let diagPos = cst[a], lensPos = cst[a + 1] - 1                  // block positions: (a, a) and (lens, a)
                        for o in Int(cOff[a])..<Int(cOff[a + 1]) {
                            let w = Double(Wb[o]); if w == 0 { continue }
                            let j = J + 30 * o, p = Int(op[o]), Bo = bob + 18 * o
                            for k in 0..<2 {
                                let r = Double(Rb[2 * o + k])
                                for m in 0..<6 {
                                    let jc = Double(j[6 * k + m]), ji = Double(j[18 + 6 * k + m])
                                    bp[6 * a + m] -= w * jc * r; lb2[6 * t + m] -= w * ji * r
                                    dpp[6 * a + m] += w * jc * jc; ldp[6 * t + m] += w * ji * ji
                                    for n in 0..<6 {
                                        vp[36 * diagPos + 6 * n + m] += w * jc * Double(j[6 * k + n])
                                        vp[36 * lensPos + 6 * n + m] += w * ji * Double(j[6 * k + n])
                                        ls2[36 * t + 6 * n + m] += w * ji * Double(j[18 + 6 * k + n])
                                    }
                                }
                            }
                            if !okp[p] { continue }
                            let H = hip.baseAddress! + 9 * p, hg = hgp.baseAddress! + 3 * p, qh = qhp.baseAddress! + 18 * p
                            for m in 0..<6 {
                                for q in 0..<3 { BH[3 * m + q] = Bo[3 * m] * H[q] + Bo[3 * m + 1] * H[3 + q] + Bo[3 * m + 2] * H[6 + q] }
                                bp[6 * a + m] += Bo[3 * m] * hg[0] + Bo[3 * m + 1] * hg[1] + Bo[3 * m + 2] * hg[2]
                                for n in 0..<6 { vp[36 * lensPos + 6 * n + m] -= qh[3 * m] * Bo[3 * n] + qh[3 * m + 1] * Bo[3 * n + 1] + qh[3 * m + 2] * Bo[3 * n + 2] }
                            }
                            // blocks (cf, a) for track observations f with image cf >= a (cf == a: diagonal block, also f == o)
                            for e in Int(pOff[p])..<Int(pOff[p + 1]) {
                                let f = Int(pObs[e]), cf = Int(oc[f]); if cf < a { continue }
                                if Wb[f] == 0 { continue }
                                let Bf = bob + 18 * f
                                var pos = diagPos
                                if cf != a {                                     // binary search for row cf among column a's off-diagonal blocks
                                    var lo = cst[a] + 1, hi = cst[a + 1] - 2
                                    while lo < hi { let mid = (lo + hi) / 2; if rix[mid] < Int32(cf) { lo = mid + 1 } else { hi = mid } }
                                    pos = lo
                                }
                                for m in 0..<6 { for n in 0..<6 {                  // row m from image cf, column n from image a: -(Bf Hi Boᵀ)
                                    vp[36 * pos + 6 * n + m] -= Bf[3 * m] * BH[3 * n] + Bf[3 * m + 1] * BH[3 * n + 1] + Bf[3 * m + 2] * BH[3 * n + 2] } }
                            }
                        }
                    }
                }
            } } } } } } } } } } } } } } } }
            // add the per-task lens partial sums (in task order) to the lens rows and the lens diagonal block (the last block)
            for t in 0..<T {
                for m in 0..<6 {
                    b[nv - 6 + m] += lensB2[6 * t + m] + lensB[6 * t + m]; D[nv - 6 + m] += lensD[6 * t + m]
                    for n in 0..<6 { V[36 * (nb - 1) + 6 * n + m] += lensS2[36 * t + 6 * n + m] + lensS[36 * t + 6 * n + m] }
                }
            }
            // damping, fixed dimensions (entry 7 m of a 6×6 block is diagonal entry m; fixed dimensions become identity rows)
            for a in 0...nCam {
                let diagPos = colStart[a]
                for m in 0..<6 { V[36 * diagPos + 7 * m] += dampP(D[6 * a + m]) }
                for pos in colStart[a]..<colStart[a + 1] {
                    let r = Int(rowIdx[pos])
                    for m in 0..<6 { for n in 0..<6 where !mask[6 * r + m] || !mask[6 * a + n] { V[36 * pos + 6 * n + m] = 0 } }
                    if r == a { for m in 0..<6 where !mask[6 * a + m] { V[36 * pos + 7 * m] = 1 } }
                }
            }
            for i in 0..<nv where !mask[i] { b[i] = 0 }
            // Jacobi scaling (like Ceres jacobi_scaling): S' = D S D, D = 1 / √diag S - otherwise focal length, distortion
            // and rotations differ by orders of magnitude and Cholesky in double loses definiteness
            var jacobiScale = [Double](repeating: 1, count: nv)
            for a in 0...nCam {
                let diagPos = colStart[a]
                for m in 0..<6 { let d = V[36 * diagPos + 7 * m]; jacobiScale[6 * a + m] = d > 0 ? 1 / d.squareRoot() : 1 }
            }
            for a in 0...nCam {
                for pos in colStart[a]..<colStart[a + 1] {
                    let r = Int(rowIdx[pos])
                    for m in 0..<6 { for n in 0..<6 { V[36 * pos + 6 * n + m] *= jacobiScale[6 * r + m] * jacobiScale[6 * a + n] } }
                }
            }
            for i in 0..<nv { b[i] *= jacobiScale[i] }
            let tF0 = Date()
            // sparse Cholesky
            var x = [Double](repeating: 0, count: nv)
            let ok: Bool = colStart.withUnsafeMutableBufferPointer { cs in rowIdx.withUnsafeMutableBufferPointer { ri in V.withUnsafeMutableBufferPointer { vp in
                var attr = SparseAttributes_t(); attr.kind = SparseSymmetric; attr.triangle = SparseLowerTriangle
                let st = SparseMatrixStructure(rowCount: Int32(nCam + 1), columnCount: Int32(nCam + 1), columnStarts: cs.baseAddress!, rowIndices: ri.baseAddress!,
                                               attributes: attr, blockSize: 6)
                let sym = SparseFactor(SparseFactorizationCholesky, st)
                let A = SparseMatrix_Double(structure: st, data: vp.baseAddress!)
                let f = SparseFactor(sym, A)
                defer { SparseCleanup(f); SparseCleanup(sym) }
                if f.status != SparseStatusOK { if BA.debug { print("    Cholesky: status \(f.status.rawValue), μ \(mu)") }; return false }
                b.withUnsafeMutableBufferPointer { bp in x.withUnsafeMutableBufferPointer { xp in
                    SparseSolve(f, DenseVector_Double(count: Int32(nv), data: bp.baseAddress!), DenseVector_Double(count: Int32(nv), data: xp.baseAddress!)) } }
                return true
            } } }
            if BA.debug { print(String(format: "      assembly %.2f s, factorization+solve %.2f s", tF0.timeIntervalSince(tA0), Date().timeIntervalSince(tF0))) }
            if !ok || x.contains(where: { !$0.isFinite }) { return nil }
            for i in 0..<nv { x[i] *= jacobiScale[i] }
            // points: δp = -Hpp⁻¹ g - Hpp⁻¹ Σ w Jpᵀ (Jc δc + Ji δK)
            var dp = [Double](repeating: 0, count: 3 * nPt)
            dp.withUnsafeMutableBufferPointer { dpp in Hi.withUnsafeBufferPointer { hip in Hg.withUnsafeBufferPointer { hgp in okP.withUnsafeBufferPointer { okp in
            pOffH.withUnsafeBufferPointer { pOff in pObsH.withUnsafeBufferPointer { pObs in ocH.withUnsafeBufferPointer { oc in x.withUnsafeBufferPointer { xp in
                DispatchQueue.concurrentPerform(iterations: T) { t in
                    for p in min(nPt, t * chunkP)..<min(nPt, (t + 1) * chunkP) where okp[p] {
                        var v = (0.0, 0.0, 0.0)
                        for e in Int(pOff[p])..<Int(pOff[p + 1]) {
                            let o = Int(pObs[e]), w = Double(Wb[o]), c = Int(oc[o]); if w == 0 { continue }
                            let j = J + 30 * o
                            for k in 0..<2 {
                                var u = 0.0; for m in 0..<6 { u += Double(j[6 * k + m]) * xp[6 * c + m] + Double(j[18 + 6 * k + m]) * xp[nv - 6 + m] }
                                v.0 += w * Double(j[12 + 3 * k]) * u; v.1 += w * Double(j[13 + 3 * k]) * u; v.2 += w * Double(j[14 + 3 * k]) * u
                            }
                        }
                        let H = hip.baseAddress! + 9 * p
                        for q in 0..<3 { dpp[3 * p + q] = -hgp[3 * p + q] - (H[3 * q] * v.0 + H[3 * q + 1] * v.1 + H[3 * q + 2] * v.2) }
                    }
                }
            } } } } } } } }
            return (x, dp)
        }

        /// LM until convergence; returns (initial cost, final cost, iterations, total CG iterations).
        func solve(rotFixed: Bool, fixed: Int, o: Opts) -> (Double, Double, Int, Int) {
            var R = Rd, t = td, X = Xd, K = Kd
            let nv = 6 * nCam + 6
            var mask = [Bool](repeating: true, count: nv)
            // gauge fixing like FixGaugeWithTwoCamsFromWorld: the image with the smallest id fixed; in the next one with baseline > 1e-9 the
            // translation coordinate with the largest baseline component is fixed (translation of T1 · T2⁻¹)
            for k in 0..<6 { mask[6 * fixed + k] = false }
            for j in 0..<nCam where j != fixed {
                var baseline = [Double](repeating: 0, count: 3)                // t_fixed - R_fixed R_jᵀ t_j
                for a in 0..<3 {
                    var s = td[3 * fixed + a]
                    for b in 0..<3 {
                        var RRt = 0.0; for k in 0..<3 { RRt += Rd[9 * fixed + 3 * a + k] * Rd[9 * j + 3 * b + k] }   // (R_fixed R_jᵀ)[a][b]
                        s -= RRt * td[3 * j + b]
                    }
                    baseline[a] = s
                }
                let axis = (0..<3).max { abs(baseline[$0]) < abs(baseline[$1]) }!
                if abs(baseline[axis]) > 1e-9 { mask[6 * j + 3 + axis] = false; break }
            }
            if rotFixed { for i in 0..<nCam { for k in 0..<3 { mask[6 * i + k] = false } } }
            if !o.refineK { for k in 0..<6 { mask[6 * nCam + k] = false } }
            var radius = 1e4, decreaseFactor = 2.0, it = 0, cgTotal = 0, needLin = true, cost0 = 0.0, first = -1.0, tPre = 0.0, tCG = 0.0
            while it < o.maxIter {
                it += 1
                let mu = Float(1 / radius), tl0 = Date()
                if needLin {
                    upload(R, t, X)
                    cost0 = evalCost(K, par(mu: mu, rotFixed: rotFixed, jac: true, o: o)); if first < 0 { first = cost0 }
                    memcpy(bufR0.contents(), bufR.contents(), 8 * nObs); memcpy(bufW0.contents(), bufW.contents(), 4 * nObs)
                    needLin = false
                }
                let tc0 = Date(); tPre += tc0.timeIntervalSince(tl0)
                guard let (x, dpD) = directStep(mu: Double(mu), mask: mask) else {
                    radius /= decreaseFactor; decreaseFactor *= 2; if radius < 1e-32 { break }; continue
                }
                tCG += Date().timeIntervalSince(tc0)
                let xv = bufXv.contents().assumingMemoryBound(to: Float.self); for i in 0..<nv { xv[i] = Float(x[i]) }
                let dp = bufDP.contents().assumingMemoryBound(to: Float.self); for i in 0..<(3 * nPt) { dp[i] = Float(dpD[i]) }
                // candidate
                var R1 = R, t1 = t, X1 = X, K1 = K
                for i in 0..<nCam {
                    if !rotFixed { R1.replaceSubrange((9 * i)..<(9 * i + 9), with: BA.leftRot([x[6 * i], x[6 * i + 1], x[6 * i + 2]], Array(R[(9 * i)..<(9 * i + 9)]))) }
                    for k in 0..<3 { t1[3 * i + k] += x[6 * i + 3 + k] }
                }
                for i in 0..<(3 * nPt) { X1[i] += dpD[i] }
                let lensParam = [0, 1, 4, 5, 6, 7]; for k in 0..<6 { K1[lensParam[k]] += x[nv - 6 + k] }   // fx, fy, k1, k2, p1, p2 (cx, cy fixed)
                upload(R1, t1, X1)
                let cost1 = evalCost(K1, par(mu: mu, rotFixed: rotFixed, jac: false, o: o))
                // predicted decrease at the linearization point (R0, W0; J untouched by evaluating the candidate)
                let pred = predicted(dp: dp)
                let rho = pred > 0 ? (cost0 - cost1) / pred : -1
                if BA.debug { print(String(format: "      predicted decrease %.4g, actual %.4g, ρ %.3f", pred, cost0 - cost1, rho)) }
                if rho > 1e-3 {
                    let dec = cost0 - cost1
                    R = R1; t = t1; X = X1; K = K1; needLin = true
                    radius = min(1e16, radius / max(1.0 / 3, 1 - pow(2 * rho - 1, 3))); decreaseFactor = 2
                    if dec <= o.ftol * cost0 { cost0 = cost1; break }
                    cost0 = cost1
                } else {
                    radius /= decreaseFactor; decreaseFactor *= 2
                    upload(R, t, X); _ = evalCost(K, par(mu: mu, rotFixed: rotFixed, jac: true, o: o))   // restore the linearization
                    if radius < 1e-32 { break }
                }
            }
            Rd = R; td = t; Xd = X; Kd = K
            if BA.debug { print(String(format: "    LM: linearization %.2f s, system %.2f s", tPre, tCG)) }
            return (first, cost0, it, cgTotal)
        }

        func write(into m: inout Model) {
            for (i, id) in imgIds.enumerated() { m.images[id]!.q = BA.quat(Array(Rd[(9 * i)..<(9 * i + 9)])); m.images[id]!.t = Array(td[(3 * i)..<(3 * i + 3)]) }
            for (k, pid) in ptIds.enumerated() { m.points[pid]!.X = Array(Xd[(3 * k)..<(3 * k + 3)]) }
            m.K = Kd
        }
    }

    // MARK: observation rejection (like ObservationManager)

    /// Reprojection error of an observation in pixels.
    static func reproj(_ m: Model, _ img: UInt32, _ X: [Double], _ xy: (Double, Double)) -> Double {
        let im = m.images[img]!, R = rot(im.q)
        let Xc = (0..<3).map { R[3 * $0] * X[0] + R[3 * $0 + 1] * X[1] + R[3 * $0 + 2] * X[2] + im.t[$0] }
        if Xc[2] <= 1e-9 { return .infinity }
        let K = m.K, x = Xc[0] / Xc[2], y = Xc[1] / Xc[2], r2 = x * x + y * y, rad = 1 + K[4] * r2 + K[5] * r2 * r2
        let u = K[0] * (x * rad + 2 * K[6] * x * y + K[7] * (r2 + 2 * x * x)) + K[2], v = K[1] * (y * rad + K[6] * (r2 + 2 * y * y) + 2 * K[7] * x * y) + K[3]
        return ((u - xy.0) * (u - xy.0) + (v - xy.1) * (v - xy.1)).squareRoot()
    }

    /// Undistortion like IterativeUndistortion (COLMAP sensor/models.h): Newton on x + d(x) = x0, 100 iterations, step limited
    /// to max(0.1 |x|, 0.1), stop when |step|² < 1e-10; nil if it did not converge (COLMAP: CamFromImg with no result).
    static func undistort(_ K: [Double], _ px: (Double, Double)) -> (Double, Double)? {
        let k1 = K[4], k2 = K[5], p1 = K[6], p2 = K[7], x0 = (px.0 - K[2]) / K[0], y0 = (px.1 - K[3]) / K[1]
        var u = x0, v = y0
        for _ in 0..<100 {
            // (du, dv) = distortion offset d(u, v); j = Jacobian of (u, v) + d(u, v)
            let r2 = u * u + v * v, rad = k1 * r2 + k2 * r2 * r2, dr = 2 * k1 + 4 * k2 * r2
            let du = u * rad + 2 * p1 * u * v + p2 * (r2 + 2 * u * u), dv = v * rad + 2 * p2 * u * v + p1 * (r2 + 2 * v * v)
            let j00 = 1 + rad + u * u * dr + 2 * p1 * v + 6 * p2 * u, j01 = u * v * dr + 2 * p1 * u + 2 * p2 * v
            let j10 = u * v * dr + 2 * p2 * v + 2 * p1 * u, j11 = 1 + rad + v * v * dr + 2 * p2 * u + 6 * p1 * v
            let resX = u + du - x0, resY = v + dv - y0, det = j00 * j11 - j01 * j10
            var sx = (j11 * resX - j01 * resY) / det, sy = (-j10 * resX + j00 * resY) / det   // Newton step j⁻¹ res
            let maxStepSq = max((u * u + v * v) * 0.01, 0.01), stepSq = sx * sx + sy * sy
            if stepSq > maxStepSq { let k = (maxStepSq / stepSq).squareRoot(); sx *= k; sy *= k }
            u -= sx; v -= sy
            if sx * sx + sy * sy < 1e-10 { return (u, v) }
        }
        return nil
    }

    /// Like ObservationManager::FilterPoints3DWithLargeReprojectionError (NORMALIZED): error = |x/z of the point - undistorted observation|
    /// (infinite behind the camera or when undistortion does not converge); a point is removed when fewer than 2 observations would remain.
    static func filterReproj(_ m: inout Model, _ maxN: Double) -> Int {
        var removed = 0, R = [UInt32: [Double]](), und = [UInt32: [(Double, Double)?]]()
        for (id, im) in m.images { R[id] = rot(im.q); und[id] = im.xy.map { undistort(m.K, $0) } }
        for pid in Array(m.points.keys) {
            var p = m.points[pid]!; var keep = [(UInt32, UInt32)](), del = [(UInt32, UInt32)](), errs = 0.0
            if p.track.count < 2 {
                removed += p.track.count
                for (img, idx) in p.track { m.images[img]!.pid[Int(idx)] = -1 }
                m.points[pid] = nil; continue
            }
            for (img, idx) in p.track {
                let Rm = R[img]!, t = m.images[img]!.t
                let Xc = (0..<3).map { Rm[3 * $0] * p.X[0] + Rm[3 * $0 + 1] * p.X[1] + Rm[3 * $0 + 2] * p.X[2] + t[$0] }
                var e = Double.infinity
                if Xc[2] >= 1e-12, let c = und[img]![Int(idx)] {
                    let dx = Xc[0] / Xc[2] - c.0, dy = Xc[1] / Xc[2] - c.1          // in normalized image coordinates
                    e = (dx * dx + dy * dy).squareRoot()
                }
                if e > maxN { del.append((img, idx)) } else { keep.append((img, idx)); errs += e }
            }
            if del.count >= p.track.count - 1 {
                removed += p.track.count; for (img, idx) in p.track { m.images[img]!.pid[Int(idx)] = -1 }; m.points[pid] = nil
            } else {
                removed += del.count; for (img, idx) in del { m.images[img]!.pid[Int(idx)] = -1 }
                p.err = errs / Double(p.track.count); p.track = keep; m.points[pid] = p
            }
        }
        return removed
    }

    /// Like Reconstruction::Normalize (extent 10, percentiles 0.1-0.9 of camera centers): X' = s (X - c), t' = s t + s R c.
    static func normalize(_ m: inout Model) {
        let ids = m.images.keys.sorted(); if ids.count < 2 { return }
        var centerCoord = [[Double]](repeating: [], count: 3)                 // centerCoord[k] = k-th coordinate of every camera center
        for id in ids {
            let im = m.images[id]!, R = rot(im.q)
            for k in 0..<3 { centerCoord[k].append(-(R[k] * im.t[0] + R[3 + k] * im.t[1] + R[6 + k] * im.t[2])) }   // C = -Rᵀ t
        }
        let last = ids.count - 1, lo = min(last, Int(floor(0.1 * Double(last)))), hi = min(last, Int(ceil(0.9 * Double(last))))
        // per axis: c = mean of the 10-90 % percentile range, d2 = squared extent of that range
        var c = [0.0, 0, 0], d2 = 0.0
        for k in 0..<3 { let v = centerCoord[k].sorted(); c[k] = v[lo...hi].reduce(0, +) / Double(hi - lo + 1); d2 += (v[hi] - v[lo]) * (v[hi] - v[lo]) }
        let s = d2 > 0 ? 10 / d2.squareRoot() : 1
        for id in ids {
            let R = rot(m.images[id]!.q), t = m.images[id]!.t
            m.images[id]!.t = (0..<3).map { s * t[$0] + s * (R[3 * $0] * c[0] + R[3 * $0 + 1] * c[1] + R[3 * $0 + 2] * c[2]) }
        }
        for pid in Array(m.points.keys) { m.points[pid]!.X = (0..<3).map { s * (m.points[pid]!.X[$0] - c[$0]) } }
    }

    /// Removes points whose largest angle between rays is smaller than minDeg.
    static func filterAngle(_ m: inout Model, _ minDeg: Double) -> Int {
        var C = [UInt32: [Double]]()
        for (id, im) in m.images { let R = rot(im.q); C[id] = (0..<3).map { k in -(R[k] * im.t[0] + R[3 + k] * im.t[1] + R[6 + k] * im.t[2]) } }
        let cmin = cos(minDeg * .pi / 180); var removed = 0
        for pid in Array(m.points.keys) {
            let p = m.points[pid]!
            let rays = p.track.map { (img, _) -> [Double] in                 // unit directions from each camera center to the point
                let c = C[img]!, d = (0..<3).map { p.X[$0] - c[$0] }, n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).squareRoot()
                return d.map { $0 / n }
            }
            var ok = false
            // like CalculateTriangulationAngle: min(angle, π - angle) - too small also for nearly opposite rays
            outer: for a in 0..<rays.count { for b in (a + 1)..<rays.count {
                let c = rays[a][0] * rays[b][0] + rays[a][1] * rays[b][1] + rays[a][2] * rays[b][2]
                if abs(c) < cmin { ok = true; break outer }
            } }
            if !ok { for (img, idx) in p.track { m.images[img]!.pid[Int(idx)] = -1 }; m.points[pid] = nil; removed += 1 }
        }
        return removed
    }

    // MARK: pipeline like GlobalMapper::IterativeBundleAdjustment

    static let debug = ProcessInfo.processInfo.environment["LIVESPLAT_BA_DEBUG"] != nil
        static let MAX_NORM_ERR = 1e-2, MIN_TRI_DEG = 1.0, NUM_ITER = 3, MIN_TRACK = 3

    static func iterative(_ m: inout Model, o: Opts = Opts()) throws {
        func lm(_ rotFixed: Bool, _ tag: String) throws {
            let t = Date(), pr = try Problem(m, minTrack: MIN_TRACK)
            let fixed = 0
            let (c0, c1, it, cg) = pr.solve(rotFixed: rotFixed, fixed: fixed, o: o)
            pr.write(into: &m)
            print(String(format: "  %@: %d images, %d points, %d observations; cost %.4g -> %.4g, LM %d, CG %d; %.1f s",
                         tag, pr.nCam, pr.nPt, pr.nObs, c0, c1, it, cg, Date().timeIntervalSince(t)))
        }
        var iter = 0
        while iter < NUM_ITER {
            try lm(true, "BA \(iter + 1)/\(NUM_ITER) fixed rotations")
            try lm(false, "BA \(iter + 1)/\(NUM_ITER) everything")
            normalize(&m)
            // reject with a threshold shrinking per iteration; re-run BA as soon as more than 0.1 % of the points were affected
            var fewRejected = true, filtered = 0
            while fewRejected && iter < NUM_ITER {
                let scaling = Double(max(3 - iter, 1))
                filtered += filterReproj(&m, scaling * MAX_NORM_ERR)
                if Double(filtered) > 1e-3 * Double(m.points.count) { fewRejected = false } else { iter += 1 }
            }
            print("  rejected observations: \(filtered)")
            if fewRejected { print("  less than 0.1 % rejected - done"); break }
            iter += 1
        }
        let a = filterReproj(&m, MAX_NORM_ERR), b = filterAngle(&m, MIN_TRI_DEG)
        print("  final rejection: observations \(a), points with small angle \(b); \(m.points.count) points remain")
    }

    /// livesplat ba-once <in> <out>: a single LM without rejection (squared loss, all points, 100 iterations) - compares the solver alone
    /// with colmap bundle_adjuster (same default settings).
    static func once(input: String, output: String) throws {
        let t = Date()
        var m = try load(input)
        var o = Opts(); o.huber = false; o.maxIter = 100; o.ftol = 0
        let pr = try Problem(m, minTrack: 2)
        let (c0, c1, it, cg) = pr.solve(rotFixed: false, fixed: 0, o: o); pr.write(into: &m)
        print(String(format: "BA once: %d images, %d points, %d observations; cost %.6g -> %.6g, LM %d, CG %d; RMS %.4f px; lens %@; %.1f s",
                     pr.nCam, pr.nPt, pr.nObs, c0, c1, it, cg, rms(m), m.K.map { String(format: "%.5g", $0) }.joined(separator: " "), Date().timeIntervalSince(t)))
        try save(m, output, rigs: "\(input)/rigs.bin")
    }

    /// livesplat ba <input model> <output model>
    static func run(input: String, output: String) throws {
        let t = Date()
        var m = try load(input)
        print("model: \(m.images.count) images, \(m.points.count) points, lens \(m.K.map { String(format: "%.4g", $0) }.joined(separator: " "))")
        try iterative(&m)
        try save(m, output, rigs: "\(input)/rigs.bin")
        print(String(format: "DONE: lens %@; %.0f s", m.K.map { String(format: "%.4g", $0) }.joined(separator: " "), Date().timeIntervalSince(t)))
    }

    // MARK: synthetic check (modeled on estimators/bundle_adjustment_test.cc: known scene, perturbation, recovery)

    /// Scene: nc cameras on a circle looking at the center, np points in a cube, OPENCV lens; exact observations + noise (px).
    static func synthetic(nc: Int, np: Int, noise: Double, drop: Double = 0.3, _ g: inout SplitMix) -> Model {
        var m = Model(); m.camId = 1; m.camModel = 4; m.w = 1280; m.h = 960
        m.K = [800, 805, 640, 480, -0.05, 0.01, 0.001, -0.0005]
        func u() -> Double { Double(g.next() % 1_000_000) / 1_000_000 }
        func gauss() -> Double { (-2 * log(max(u(), 1e-12))).squareRoot() * cos(2 * .pi * u()) }
        var Rs = [[Double]](), ts = [[Double]]()
        for k in 0..<nc {
            // camera center C on a half circle; look-at rotation with rows x (right), y = z × x, z (towards the origin)
            let a = 2 * Double.pi * Double(k) / Double(nc) * 0.5, C = [4 * sin(a), 0.3 * sin(3 * a), -4 * cos(a)]
            let z = C.map { -$0 / 4.0 }, zn = (z[0] * z[0] + z[1] * z[1] + z[2] * z[2]).squareRoot(), axisZ = z.map { $0 / zn }
            let up = [0.0, 1, 0], x0 = [up[1] * axisZ[2] - up[2] * axisZ[1], up[2] * axisZ[0] - up[0] * axisZ[2], up[0] * axisZ[1] - up[1] * axisZ[0]]
            let xn = (x0[0] * x0[0] + x0[1] * x0[1] + x0[2] * x0[2]).squareRoot(), axisX = x0.map { $0 / xn }
            let axisY = [axisZ[1] * axisX[2] - axisZ[2] * axisX[1], axisZ[2] * axisX[0] - axisZ[0] * axisX[2], axisZ[0] * axisX[1] - axisZ[1] * axisX[0]]
            let R = axisX + axisY + axisZ, t = (0..<3).map { r in -(R[3 * r] * C[0] + R[3 * r + 1] * C[1] + R[3 * r + 2] * C[2]) }
            Rs.append(R); ts.append(t)
            m.images[UInt32(k + 1)] = Img(q: quat(R), t: t, cam: 1, name: "s\(k)", xy: [], pid: [])
        }
        for j in 0..<np {
            let X = [2 * u() - 1, 2 * u() - 1, 2 * u() - 1]; var track = [(UInt32, UInt32)]()
            for k in 0..<nc {
                var xy = (0.0, 0.0)
                let R = Rs[k], t = ts[k], Xc = (0..<3).map { R[3 * $0] * X[0] + R[3 * $0 + 1] * X[1] + R[3 * $0 + 2] * X[2] + t[$0] }
                let K = m.K, x = Xc[0] / Xc[2], y = Xc[1] / Xc[2], r2 = x * x + y * y, rad = 1 + K[4] * r2 + K[5] * r2 * r2
                xy = (K[0] * (x * rad + 2 * K[6] * x * y + K[7] * (r2 + 2 * x * x)) + K[2] + noise * gauss(),
                      K[1] * (y * rad + K[6] * (r2 + 2 * y * y) + 2 * K[7] * x * y) + K[3] + noise * gauss())
                if xy.0 < 0 || xy.0 > 1280 || xy.1 < 0 || xy.1 > 960 || u() < drop { continue }
                let id = UInt32(k + 1); track.append((id, UInt32(m.images[id]!.xy.count)))
                m.images[id]!.xy.append(xy); m.images[id]!.pid.append(Int64(j + 1))
            }
            if track.count >= 3 { m.points[Int64(j + 1)] = Pt(X: X, rgb: [0, 0, 0], err: 0, track: track) }
            else { for (id, idx) in track { m.images[id]!.pid[Int(idx)] = -1 } }
        }
        return m
    }

    /// Camera centers of the model (sorted by id).
    static func centers(_ m: Model) -> [[Double]] {
        m.images.keys.sorted().map { id in let im = m.images[id]!, R = rot(im.q); return (0..<3).map { k in -(R[k] * im.t[0] + R[3 + k] * im.t[1] + R[6 + k] * im.t[2]) } }
    }

    /// Pose error vs. ground truth after a similarity alignment without rotation (least-squares scale and translation; rotations compared
    /// directly): (largest rotation angle in degrees, largest center error).
    static func poseError(_ m: Model, _ truth: Model) -> (Double, Double) {
        let ce = centers(m), ct = centers(truth), n = Double(ce.count)
        let me = (0..<3).map { k in ce.reduce(0) { $0 + $1[k] } / n }, mt = (0..<3).map { k in ct.reduce(0) { $0 + $1[k] } / n }
        var num = 0.0, den = 0.0
        for i in ce.indices { for k in 0..<3 { num += (ce[i][k] - me[k]) * (ct[i][k] - mt[k]); den += (ce[i][k] - me[k]) * (ce[i][k] - me[k]) } }
        let sc = num / den
        var maxC = 0.0, maxR = 0.0
        for (i, id) in m.images.keys.sorted().enumerated() {
            maxC = max(maxC, (0..<3).map { k in sc * (ce[i][k] - me[k]) + mt[k] - ct[i][k] }.map { $0 * $0 }.reduce(0, +).squareRoot())
            let A = rot(m.images[id]!.q), B = rot(truth.images[id]!.q)
            var tr = 0.0; for r in 0..<3 { for k in 0..<3 { tr += A[3 * r + k] * B[3 * r + k] } }   // trace of A Bᵀ
            maxR = max(maxR, acos(min(1, max(-1, (tr - 1) / 2))) * 180 / .pi)
        }
        return (maxR, maxC)
    }

    static func rms(_ m: Model) -> Double {
        var s = 0.0, n = 0
        for p in m.points.values { for (img, idx) in p.track { let e = reproj(m, img, p.X, m.images[img]!.xy[Int(idx)]); s += e * e; n += 1 } }
        return (s / Double(max(n, 1))).squareRoot()
    }

    static func test() throws {
        var g = SplitMix(7), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("FAILED: \(what)") }; ok += 1; print("  ok: \(what)") }
        for (noise, huber) in [(0.0, false), (0.5, false), (0.5, true)] {
            let truth = synthetic(nc: 30, np: 3000, noise: noise, &g); var m = truth
            for id in m.images.keys where id != 1 {                          // image 1 = gauge (fixed)
                let w = (0..<3).map { _ in (Double(g.next() % 1000) / 1000 - 0.5) * 0.02 }
                m.images[id]!.q = quat(leftRot(w, rot(m.images[id]!.q))); m.images[id]!.t = m.images[id]!.t.map { $0 + (Double(g.next() % 1000) / 1000 - 0.5) * 0.05 }
            }
            for pid in m.points.keys { m.points[pid]!.X = m.points[pid]!.X.map { $0 + (Double(g.next() % 1000) / 1000 - 0.5) * 0.05 } }
            m.K[0] *= 1.03; m.K[1] *= 0.98; m.K[4] = 0; m.K[5] = 0; m.K[6] = 0; m.K[7] = 0
            let r0 = rms(m), pr = try Problem(m, minTrack: 3)
            var o = Opts(); o.huber = huber; o.ftol = 1e-10
            let t = Date(); let (c0, c1, it, cg) = pr.solve(rotFixed: false, fixed: 0, o: o); pr.write(into: &m)
            let r1 = rms(m), df = abs(m.K[0] / truth.K[0] - 1)
            print(String(format: "  noise %.1f px%@: RMS %.2f -> %.4f px, cost %.3g -> %.3g, LM %d, CG %d, %.2f s; fx %.2f (truth %.0f), k1 %.4f (%.4f)",
                         noise, huber ? " Huber" : "", r0, r1, c0, c1, it, cg, Date().timeIntervalSince(t), m.K[0], truth.K[0], m.K[4], truth.K[4]))
            if noise == 0 { try expect(r1 < 0.02 && df < 1e-3, "no noise: RMS < 0.02 px, fx within 0.1 %") }
            else {                                                            // noise per coordinate -> 2D error √2 · noise (minus degrees of freedom)
                let e = noise * 2.0.squareRoot()
                try expect(r1 < e * 1.01 && r1 > e * 0.9 && df < 5e-3, "noise \(noise) px\(huber ? " Huber" : ""): RMS ≈ √2 · noise (\(String(format: "%.3f", r1)) vs. \(String(format: "%.3f", e))), fx within 0.5 %")
            }
        }
        print("BA checks: \(ok) ok")
    }
}
