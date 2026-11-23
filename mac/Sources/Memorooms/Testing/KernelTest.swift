// Kernel self-test: every kernel library and variant the program loads compiles (with the same options and pipeline creation as
// GPU.load), every kernel the code dispatches is defined in the library it is loaded from, every defined kernel is dispatched, and no
// kernel name appears in two libraries (GPU caches pipelines by name) - a broken kernel fails here, not mid-run.
import Foundation
import Metal

enum KernelTest {
    /// Libraries as the program loads them: name, source, kernels dispatched from it (keep in sync with gpu.run / run1 / runGroups / pipeline calls).
    static func libraries() throws -> [(name: String, src: String, dispatched: [String])] {
        [("gather", try Paths.kernel("gather"), ["gather"]),
         ("project", try Paths.kernel("project"), ["cull", "pfwd"]),
         ("project (PBWD_COMPACT)", try Trainer.compactProjectSource(), ["pbwd_c"]),
         ("raster", try Paths.kernel("raster"), ["fwd4", "bwd4"]),
         ("util", try Paths.kernel("util"), ["qnorm"]),
         ("sort", try Paths.kernel("sort"), ["tile_count", "tile_emit", "scan_excl", "scan_sums", "scan_blocks", "rs_hist", "rs_scatter", "tile_ranges", "tile_len"]),
         ("train", try Trainer.kernelSource(), ["compact", "vis_u32", "gather_xyz", "gfit", "prep", "ssim_fwd", "ssim_bwd", "inv_fill", "inv_set",
                                                 "adam_s", "plane_c", "plane_g", "grads", "tend", "xyz_norm", "dext", "post", "post2", "thick3"]),
         ("densify", try Paths.kernel("densify"), ["dens_flags", "dens_final", "dens_index", "dens_new", "dens_halve", "dens_rows"]),
         ("live", try Paths.kernel("live"), ["to_tex"]),
         ("init", try Init.kernelSource(), ["carve", "confirm", "color", "march"]),
         ("depthcons", try Paths.kernel("depthcons"), ["pairs", "points", "dc_adam"]),
         ("sift", try Paths.kernel("sift"), ["sift_up2", "sift_down2", "sift_gauss", "sift_dog", "sift_grad", "sift_detect", "sift_orient", "sift_descr"]),
         ("match", try Paths.kernel("match"), ["top2", "top2c"]),
         ("ransac", try Paths.kernel("ransac"), [Ransac.Kind.f.kernel, Ransac.Kind.h.kernel, Ransac.Kind.e.kernel]),
         ("ba", try Paths.kernel("ba"), ["lin", "mdl"]),
         ("gp", try Paths.kernel("gp"), ["glin", "gds"]),
         ("sog", try Paths.kernel("sog"), ["sog_nearest"])]
    }

    /// Kernels defined but deliberately not dispatched (library -> names).
    static let notDispatched: [String: Set<String>] = [:]

    static func test() throws {
        let gpu = GPU.shared
        let libs = try libraries()
        // every embedded Kernels/*.metal file is loaded by some library above
        let covered = Set(libs.map { String($0.name.split(separator: " ")[0]) })
        let unused = Set(EmbeddedKernels.files.keys).subtracting(covered)
        guard unused.isEmpty else { throw Fail("FAILED: kernels: Kernels/\(unused.sorted()) not covered by the test") }
        var libraryOf = [String: String]()                                    // kernel name -> library (as GPU.load keys it)
        var defined = [String: Set<String>](), used = [String: Set<String>]()   // per library, over all its variants
        for (name, src, dispatched) in libs {
            let library = String(name.split(separator: " ")[0])
            let lib: MTLLibrary
            do { lib = try gpu.compile(src) } catch { throw Fail("FAILED: kernels: \(name) does not compile: \(error)") }
            for f in lib.functionNames {
                guard let fn = lib.makeFunction(name: f) else { throw Fail("FAILED: kernels: \(name): no function \(f)") }
                do { _ = try gpu.dev.makeComputePipelineState(function: fn) } catch { throw Fail("FAILED: kernels: \(name): pipeline \(f): \(error)") }
            }
            let missing = Set(dispatched).subtracting(lib.functionNames)
            guard missing.isEmpty else { throw Fail("FAILED: kernels: \(name): missing kernels \(missing.sorted())") }
            defined[library, default: []].formUnion(lib.functionNames); used[library, default: []].formUnion(dispatched)
            for f in lib.functionNames {
                if let other = libraryOf[f], other != library { throw Fail("FAILED: kernels: \(f) defined in both \(other) and \(library)") }
                libraryOf[f] = library
            }
            print("  ok: kernels: \(name): \(lib.functionNames.count) functions, \(dispatched.count) dispatched present")
        }
        for (library, kernels) in defined {
            let unusedKernels = kernels.subtracting(used[library] ?? []).subtracting(notDispatched[library] ?? [])
            guard unusedKernels.isEmpty else { throw Fail("FAILED: kernels: \(library): kernels never dispatched \(unusedKernels.sorted())") }
        }
        print("  ok: kernels: every defined kernel is dispatched")
        // pbwd_c exists only in the PBWD_COMPACT build of project.metal
        let plain = try gpu.compile(Paths.kernel("project")).functionNames, compact = try gpu.compile(Trainer.compactProjectSource()).functionNames
        guard !plain.contains("pbwd"), !plain.contains("pbwd_c"), compact.contains("pbwd_c"), !compact.contains("pbwd") else {
            throw Fail("FAILED: kernels: pbwd_c only in the PBWD_COMPACT build: \(plain) / \(compact)")
        }
        print("  ok: kernels: pbwd_c only in the PBWD_COMPACT build")
        // GPU.load refuses a name already loaded from another library
        let probe = "kernel void qnorm(device float* q [[buffer(0)]], uint i [[thread_position_in_grid]]) { q[i] = 0; }"
        try Render.kernels()
        var refused = false
        do { try gpu.load("#include <metal_stdlib>\nusing namespace metal;\n" + probe, library: "kernel-test") } catch { refused = true }
        guard refused else { throw Fail("FAILED: kernels: GPU.load accepted qnorm from a second library") }
        print("  ok: kernels: unique names across \(Set(libraryOf.values).count) libraries, duplicates refused by GPU.load")
        // exclusive scan (one group and multi-group) against the CPU, sizes around the block boundaries
        try TileSort.load()
        var rng = SplitMix(7)
        for n in [1, 1000, 1025, 4 * GPU.SCAN_BLOCK, 4 * GPU.SCAN_BLOCK + 1, 5 * GPU.SCAN_BLOCK - 3, 3_000_001] {
            let a = (0..<n).map { _ in UInt32(rng.next() % 5) }, ab = gpu.buf(a), ob = gpu.zeros(4 * n), tb = gpu.zeros(4)
            gpu.batch { cb in gpu.scan(ab, ob, n, tb, cmd: cb) }
            var acc: UInt32 = 0; let op = ob.ptr(UInt32.self)
            for i in 0..<n { guard op[i] == acc else { throw Fail("FAILED: kernels: scan n=\(n) at \(i): \(op[i]) != \(acc)") }; acc += a[i] }
            guard tb.ptr(UInt32.self)[0] == acc else { throw Fail("FAILED: kernels: scan n=\(n) total") }
        }
        print("  ok: kernels: exclusive scan matches the CPU (one group and multi-group)")
    }
}
