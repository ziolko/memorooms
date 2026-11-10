// Densification on the GPU: gaussian flags (pruned / hot / large), thresholds, lists of clones and
// splits (scan), new rows with SplitMix64 noise computed on the GPU (the same sequence as on the CPU: value t from state s = mix(s + γ·(t+1))),
// array compaction (kept rows -> scratch buffer -> back) and appending new ones at the end. Scratch buffers from a pool, no allocations
// after the first time.
import Foundation
import Metal

extension Trainer {
    func densifyGPU(_ ext: Float, _ srng: inout SplitMix) -> (Int, Int, Int) {
        let n = model.n, KR = model.restK * 3
        var lapTimes = [Double](); var lapStart = Date(); func lap() { lapTimes.append(Date().timeIntervalSince(lapStart)); lapStart = Date() }
        let meanGrad = buf("d_g", 4 * n), fl = buf("d_fl", n)
        gpu.run("dens_flags", n, [gacc, gcnt, model.opac, model.ls3, meanGrad, fl, Int32(n), Trainer.GRAD_THR, Float(log(Trainer.MAX_SIZE * 2)), Float(log(0.01 * ext)), Trainer.PRUNE_OPAC])
        // threshold: at most DENSIFY_MAX_FRAC at once (largest gradients) - hot values on the CPU (shared memory)
        let maxHot = Int(Trainer.DENSIFY_MAX_FRAC * Double(n)), gp = meanGrad.ptr(Float.self), fp = fl.ptr(UInt8.self)
        hotVals.removeAll(keepingCapacity: true)
        for i in 0..<n where fp[i] & 2 != 0 { hotVals.append(gp[i]) }
        var gradCut: Float = 0, useGradCut: Int32 = 0
        if hotVals.count > maxHot && maxHot > 0 { hotVals.sort(by: >); gradCut = hotVals[maxHot - 1]; useGradCut = 1 }
        lap()
        let room = Trainer.MAX_GAUSS - n
        // per row 0/1 flags (keep, clone, split), their exclusive scans (= output row), totals, and the lists of clone / split sources
        let kU = buf("d_kU", 4 * n), cU = buf("d_cU", 4 * n), sU = buf("d_sU", 4 * n), kO = buf("d_kO", 4 * n), cO = buf("d_cO", 4 * n), sO = buf("d_sO", 4 * n)
        let tk = buf("d_tk", 4), tc = buf("d_tc", 4), ts = buf("d_ts", 4), cIdx = buf("d_cI", 4 * n), sIdx = buf("d_sI", 4 * n)
        gpu.batch { cb in
            gpu.run("dens_final", n, [meanGrad, fl, kU, cU, sU, Int32(n), gradCut, useGradCut, Int32(room)], cmd: cb)
            gpu.run1("scan_excl", [kU, kO, Int32(n), tk], cmd: cb); gpu.run1("scan_excl", [cU, cO, Int32(n), tc], cmd: cb); gpu.run1("scan_excl", [sU, sO, Int32(n), ts], cmd: cb)
            gpu.run("dens_index", n, [cU, cO, cIdx, Int32(n)], cmd: cb); gpu.run("dens_index", n, [sU, sO, sIdx, Int32(n)], cmd: cb)
        }
        lap()
        let nK = Int(tk.ptr(UInt32.self)[0]), nC = Int(tc.ptr(UInt32.self)[0]), nS = Int(ts.ptr(UInt32.self)[0]), nAdd = nC + 2 * nS
        precondition(nK + nAdd <= max(Trainer.MAX_GAUSS, n), "densification: over MAX_GAUSS")   // room <= 0: no new ones (nAdd = 0)
        if nK + nAdd > cap {                                                    // not enough room: capacity ×1.5 (one-off reallocation)
            let newCap = max(nK + nAdd, min(Trainer.MAX_GAUSS, cap * 3 / 2)); model.reserve(newCap)
            func grown(_ old: MTLBuffer, _ floatsPerRow: Int) -> MTLBuffer {   // newCap rows, the first n copied
                let b = gpu.zeros(4 * floatsPerRow * newCap); memcpy(b.contents(), old.contents(), 4 * floatsPerRow * n); return b
            }
            for (nm, k) in dims() where k > 0 {
                mBufs[nm] = grown(mBufs[nm]!, k)
                vBufs[nm] = grown(vBufs[nm]!, k)
            }
            gacc = grown(gacc, 1); gcnt = grown(gcnt, 1); cap = newCap
            print("  model capacity -> \(newCap)")
        }
        // generator states: clones (4 values per row), splits j = 0 and 1 (like successive normals calls on the CPU)
        let G: UInt64 = 0x9E3779B97F4A7C15, sC = srng.s, sS0 = sC &+ G &* UInt64(4 * nC), sS1 = sS0 &+ G &* UInt64(4 * nS)
        srng.s = sS1 &+ G &* UInt64(4 * nS)
        var dp = DP(nC: UInt32(nC), nS: UInt32(nS), sC: sC, sS0: sS0, sS1: sS1, KR: Int32(KR))
        let aM = buf("d_aM", 12 * nAdd), aL = buf("d_aL", 12 * nAdd), aQ = buf("d_aQ", 16 * nAdd), aO = buf("d_aO", 4 * nAdd), aD = buf("d_aD", 12 * nAdd), aR = buf("d_aR", 4 * KR * nAdd)
        let tmp = buf("d_tmp", 4 * max(KR, 4) * n)                                 // scratch: kept rows of the longest array
        let adds: [String: MTLBuffer] = ["means": aM, "ls3": aL, "quats": aQ, "opac": aO, "dc": aD, "rest": aR]
        gpu.batch { cb in
            if nAdd > 0 {
                gpu.run("dens_new", nAdd, [model.means, model.ls3, model.quats, model.opac, model.dc, model.rest, cIdx, sIdx, Data(bytes: &dp, count: MemoryLayout<DP>.stride),
                                           aM, aL, aQ, aO, aD, aR], cmd: cb)
                if nC > 0 { gpu.run("dens_halve", nC, [model.opac, cIdx, UInt32(nC)], cmd: cb) }
            }
            // compaction: param -> tmp (kept), tmp -> param, appended at the end; Adam states likewise, new rows 0
            for (nm, k) in dims() where k > 0 {
                let param = params().first { $0.0 == nm }!.1
                for (b, isParam) in [(param, true), (mBufs[nm]!, false), (vBufs[nm]!, false)] {
                    gpu.run("dens_rows", n, [b, tmp, kU, kO, Int32(k), Int32(n)], cmd: cb)
                    let bl = cb.makeBlitCommandEncoder()!
                    bl.copy(from: tmp, sourceOffset: 0, to: b, destinationOffset: 0, size: 4 * k * nK)
                    if nAdd > 0 {
                        if isParam { bl.copy(from: adds[nm]!, sourceOffset: 0, to: b, destinationOffset: 4 * k * nK, size: 4 * k * nAdd) }
                        else { bl.fill(buffer: b, range: (4 * k * nK)..<(4 * k * (nK + nAdd)), value: 0) }
                    }
                    bl.endEncoding()
                }
            }
            let bl = cb.makeBlitCommandEncoder()!
            bl.fill(buffer: gacc, range: 0..<(4 * (nK + nAdd)), value: 0); bl.fill(buffer: gcnt, range: 0..<(4 * (nK + nAdd)), value: 0); bl.endEncoding()
        }
        lap(); if ProcessInfo.processInfo.environment["LSP_PROF"] == "1" { print("  densification: flags+threshold \(Int(lapTimes[0] * 1000)) ms, scans \(Int(lapTimes[1] * 1000)) ms, rows \(Int(lapTimes[2] * 1000)) ms; hot \(hotVals.count)") }
        model.n = nK + nAdd
        return (n - nK, nC, nS)                                                     // pruned (including split originals), clones, splits
    }

    struct DP { var nC: UInt32, nS: UInt32; var sC: UInt64, sS0: UInt64, sS1: UInt64; var KR: Int32 }
}
