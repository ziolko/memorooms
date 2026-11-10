// Kernel self-test: every kernel library and variant the program loads compiles (with the same options and pipeline creation as
// GPU.load), and every kernel the code dispatches is defined in the library it is loaded from - a broken kernel fails here, not mid-run.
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
         ("sort", try Paths.kernel("sort"), ["tile_count", "tile_emit", "scan_excl", "rs_hist", "rs_scatter", "tile_ranges", "tile_len"]),
         ("train", try Trainer.kernelSource(), ["compact", "vis_u32", "gather_xyz", "gfit", "prep", "ssim_fwd", "ssim_bwd", "inv_fill", "inv_set",
                                                 "adam_s", "plane_c", "plane_g", "grads", "tend", "xyz_norm", "dext", "post", "post2", "adam", "thick3"]),
         ("densify", try Paths.kernel("densify"), ["dens_flags", "dens_final", "dens_index", "dens_new", "dens_halve", "dens_rows"]),
         ("live", try Paths.kernel("live"), ["to_tex"]),
         ("init", try Init.kernelSource(), ["carve", "confirm", "color", "march"]),
         ("depthcons", try Paths.kernel("depthcons"), ["pairs", "points", "adam"]),
         ("sift", try Paths.kernel("sift"), ["sift_up2", "sift_down2", "sift_gauss", "sift_dog", "sift_grad", "sift_detect", "sift_orient", "sift_descr"]),
         ("match", try Paths.kernel("match"), ["top2", "top2c"]),
         ("ransac", try Paths.kernel("ransac"), [Ransac.Kind.f.kernel, Ransac.Kind.h.kernel, Ransac.Kind.e.kernel]),
         ("ba", try Paths.kernel("ba"), ["lin", "mdl"]),
         ("gp", try Paths.kernel("gp"), ["glin", "gds"])]
    }

    static func test() throws {
        let gpu = GPU.shared
        let libs = try libraries()
        // every embedded Kernels/*.metal file is loaded by some library above
        let covered = Set(libs.map { String($0.name.split(separator: " ")[0]) })
        let unused = Set(EmbeddedKernels.files.keys).subtracting(covered)
        guard unused.isEmpty else { throw Fail("FAILED: kernels: Kernels/\(unused.sorted()) not covered by the test") }
        for (name, src, dispatched) in libs {
            let lib: MTLLibrary
            do { lib = try gpu.compile(src) } catch { throw Fail("FAILED: kernels: \(name) does not compile: \(error)") }
            for f in lib.functionNames {
                guard let fn = lib.makeFunction(name: f) else { throw Fail("FAILED: kernels: \(name): no function \(f)") }
                do { _ = try gpu.dev.makeComputePipelineState(function: fn) } catch { throw Fail("FAILED: kernels: \(name): pipeline \(f): \(error)") }
            }
            let missing = Set(dispatched).subtracting(lib.functionNames)
            guard missing.isEmpty else { throw Fail("FAILED: kernels: \(name): missing kernels \(missing.sorted())") }
            print("  ok: kernels: \(name): \(lib.functionNames.count) functions, \(dispatched.count) dispatched present")
        }
        // the pbwd variants: plain pbwd only without PBWD_COMPACT, pbwd_c only with it
        let plain = try gpu.compile(Paths.kernel("project")).functionNames, compact = try gpu.compile(Trainer.compactProjectSource()).functionNames
        guard plain.contains("pbwd"), !plain.contains("pbwd_c"), compact.contains("pbwd_c"), !compact.contains("pbwd") else {
            throw Fail("FAILED: kernels: pbwd variants: \(plain) / \(compact)")
        }
        print("  ok: kernels: pbwd / pbwd_c variants")
    }
}
