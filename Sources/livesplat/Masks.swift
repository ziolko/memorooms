// Krok 2 (stage3/steps/s02_masks.py): wybór klatek kluczowych i maski osób.
// - klatki kluczowe: w każdym oknie STEP kolejnych klatek najostrzejsza, jeśli nie należy do najbardziej rozmytych (ostrość >= kwantyl
//   SHARP_Q z ±1 s) - rozmyte z obrotu odpadają;
// - maska osoby: Mask2Former COCO panoptic swin-tiny w CoreML (swift/convert/mask2former.py; obraz jak w Pythonie: 640×480 dwusześciennie,
//   384×384 dwuliniowo, normalizacja ImageNet), udział klasy „person” > 0.5 albo osoba = klasa o największym wyniku, poszerzone elipsą DIL px;
//   pasy dopełnienia też wycięte. Lustra nie są wycinane (decyzja 28.10).
// Zapis <D>/keyframes.json ({"key": [...]}), <D>/masks/f_<n>.png (640×480, 255 = piksel używany).
import CoreML
import Foundation

enum Masks {
    static let STEP = 3, SHARP_Q = 0.25, KEY_RATE = 5.0, WIN_S = 2.0           // STEP i okno ostrości przy 15 klatkach/s
    /// Okno wyboru (klatek) z tempa klatek w video.json: ~KEY_RATE klatek kluczowych/s (15 kl./s -> 3, 10 -> 2), okno ostrości ±WIN_S s.
    static func steps(_ fr: [Frames.FrameRec]) -> (Int, Int) {
        guard fr.count > 1, let t = fr.last?.time, t > 0 else { return (STEP, 30) }
        let rate = Double(fr.count - 1) / t
        return (max(1, Int((rate / KEY_RATE).rounded())), max(1, Int((rate * WIN_S).rounded())))
    }
    static let THR = 0.5, DIL = 19

    struct Keyframes: Codable { let key: [Int] }

    /// Kwantyl jak numpy (interpolacja liniowa między posortowanymi).
    static func quantile(_ a: ArraySlice<Double>, _ q: Double) -> Double {
        let s = a.sorted(); let pos = q * Double(s.count - 1); let i = Int(pos.rounded(.down)), f = pos - Double(i)
        return i + 1 < s.count ? s[i] + (s[i + 1] - s[i]) * f : s[i]
    }

    static func select(_ sh: [Double], step: Int = STEP, win: Int = 30) -> [Int] {
        if step <= 1 { return Array(sh.indices) }                                // tempo <= KEY_RATE (sekwencja zdjęć): bez sąsiadów do wyboru, wszystkie klatki (7.11)
        var key = [Int]()
        for k in stride(from: 0, to: sh.count, by: step) {
            var k2 = k
            for j in k..<min(k + step, sh.count) where sh[j] > sh[k2] { k2 = j }
            if sh[k2] >= quantile(sh[max(0, k2 - win)..<min(sh.count, k2 + win + 1)], SHARP_Q) { key.append(k2) }
        }
        return key
    }

    /// Element strukturalny elipsy jak cv2.getStructuringElement(MORPH_ELLIPSE, (n, n)): połowa szerokości wiersza dy.
    static func ellipseHalfWidths(_ n: Int) -> [Int] {
        let r = n / 2, c = n / 2; let inv = 1.0 / Double(r * r)
        return (0..<n).map { i in let dy = i - r; return Int((Double(c) * (Double(r * r - dy * dy) * inv).squareRoot()).rounded(.toNearestOrEven)) }
    }

    /// Poszerzenie maski binarnej elipsą (poza obrazem nic nie dokłada, jak cv2.dilate).
    static func dilate(_ m: [Bool], _ w: Int, _ h: Int, _ n: Int) -> [Bool] {
        let hw = ellipseHalfWidths(n), r = n / 2
        var hor = [Int: [Bool]]()                                               // poziome poszerzenie o dx (z sum prefiksowych)
        for dx in Set(hw) {
            var o = [Bool](repeating: false, count: w * h)
            for y in 0..<h {
                var pre = [Int](repeating: 0, count: w + 1)
                for x in 0..<w { pre[x + 1] = pre[x] + (m[y * w + x] ? 1 : 0) }
                for x in 0..<w { o[y * w + x] = pre[min(w, x + dx + 1)] - pre[max(0, x - dx)] > 0 }
            }
            hor[dx] = o
        }
        var out = [Bool](repeating: false, count: w * h)
        for i in 0..<n {
            let dy = i - r, row = hor[hw[i]]!
            for y in max(0, -dy)..<min(h, h - dy) {
                let s = (y + dy) * w, d = y * w
                for x in 0..<w where row[s + x] { out[d + x] = true }
            }
        }
        return out
    }

    static func loadModel(_ name: String, units: MLComputeUnits = .cpuAndGPU) throws -> MLModel {
        let dir = Paths.models
        let pkg = URL(fileURLWithPath: "\(dir)/\(name).mlpackage"), compiled = URL(fileURLWithPath: "\(dir)/\(name).mlmodelc")
        if !FileManager.default.fileExists(atPath: compiled.path) {
            let tmp = try MLModel.compileModel(at: pkg)
            try FileManager.default.moveItem(at: tmp, to: compiled)
        }
        let cfg = MLModelConfiguration(); cfg.computeUnits = units
        return try MLModel(contentsOf: compiled, configuration: cfg)
    }

    static func run(D: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json"))
        let video = try JSONDecoder().decode(Frames.Video.self, from: data); let fr = video.frames
        let (step, win) = steps(fr), key = select(fr.map { $0.sharp }, step: step, win: win)
        try JSONEncoder().encode(Keyframes(key: key)).write(to: URL(fileURLWithPath: "\(D)/keyframes.json"))
        print("klatki kluczowe: \(key.count) z \(fr.count)")
        try FileManager.default.createDirectory(atPath: "\(D)/masks", withIntermediateDirectories: true)
        let valid = try Image8.read("\(D)/valid.png", channels: 1)
        var padN = [Bool](repeating: false, count: 640 * 480)                   // cv2.INTER_NEAREST: piksel (3x, 3y)
        for y in 0..<480 { for x in 0..<640 { padN[y * 640 + x] = valid.px[(y * valid.h / 480) * valid.w + x * valid.w / 640] < 128 } }
        let model = try loadModel("Mask2FormerPerson")
        let mean = [0.485, 0.456, 0.406].map { Float($0) }, std = [0.229, 0.224, 0.225].map { Float($0) }
        let todo = key; let t0 = Date(); var cov = 0.0
        let inp = try MLMultiArray(shape: [1, 3, 384, 384], dataType: .float32)
        for (n, k) in todo.enumerated() {
            let im = try Image8.read("\(D)/video/\(fr[k].file)")
            let x = Resample.resize(Resample.resize(im, 640, 480, .bicubic), 384, 384, .bilinear)
            let p = inp.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<(384 * 384) {
                for c in 0..<3 { p[c * 384 * 384 + i] = (Float(x.px[3 * i + 2 - c]) / 255 - mean[c]) / std[c] }   // BGR -> RGB
            }
            if let dump = ProcessInfo.processInfo.environment["LIVESPLAT_DUMP"], fr[k].file.hasPrefix(dump) {   // diagnostyka: wejście sieci
                try Data(bytes: p, count: 3 * 384 * 384 * 4).write(to: URL(fileURLWithPath: "\(D)/dump_\(dump).f32"))
            }
            let m: [Bool] = try autoreleasepool {                              // wynik sieci (IOSurface) zwalniany od razu, nie na końcu procesu
                let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["pixels": inp]))
                let share = out.featureValue(for: "share")!.multiArrayValue!, top = out.featureValue(for: "top")!.multiArrayValue!
                let sp = share.dataPointer.assumingMemoryBound(to: Float.self), tp = top.dataPointer.assumingMemoryBound(to: Float.self)
                var m = [Bool](repeating: false, count: 640 * 480)
                for i in 0..<(640 * 480) {
                    let b = tp[i] > 0.5 ? 255.0 : (Double(sp[i]) * 255).rounded(.toNearestOrEven)   // jak torch: round(udział·255) jako bajt
                    m[i] = b > THR * 255
                }
                return m
            }
            var d = dilate(m, 640, 480, DIL)
            for i in 0..<(640 * 480) where padN[i] { d[i] = true }
            var o = Image8(w: 640, h: 480, c: 1)
            for i in 0..<(640 * 480) { o.px[i] = d[i] ? 0 : 255 }
            try o.write("\(D)/masks/\(fr[k].file.dropLast(4)).png")
            cov += Double(d.filter { $0 }.count) / Double(640 * 480)
            if n % 20 == 0 { Progress.report(Double(n) / Double(todo.count)) }
            if n % 500 == 0 { print("\(n)/\(todo.count); \(Int(Date().timeIntervalSince(t0))) s") }
        }
        // klatki spoza kluczowych niepotrzebne w dalszych krokach (COLMAP, sesja, głębia, trening, pokaz slajdów) - usuwane (miejsce na dysku)
        let keep = Set(key.map { fr[$0].file }); var freed = 0
        for f in fr where !keep.contains(f.file) { if (try? FileManager.default.removeItem(atPath: "\(D)/video/\(f.file)")) != nil { freed += 1 } }
        print(String(format: "GOTOWE: maska (osoba + pasy) średnio %.1f %% kadru; usunięte klatki spoza kluczowych: %d; %.0f s", cov / Double(todo.count) * 100,
                     freed, Date().timeIntervalSince(t0)))
    }
}
