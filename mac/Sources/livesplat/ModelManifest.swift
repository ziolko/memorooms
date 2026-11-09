// Wygenerowane przez package_models.sh (2026-11-09) - nie edytować ręcznie.
enum ModelManifest {
    struct Part { let file: String; let bytes: Int64; let sha256: String }
    struct File { let name: String; let bytes: Int64; let sha256: String; let parts: [Part] }
    static let base = "https://files.memorooms.app/v1"
    static let files: [File] = [
        File(name: "Mask2FormerPerson", bytes: 178350363, sha256: "dfdc1cb3cefa4fe1255bd5af07c60d6e234988639970c0a189e4834d9687343b", parts: [
            Part(file: "Mask2FormerPerson.mlmodelc.zip.part00", bytes: 100000000, sha256: "9ecc02d0b9fca2d6d274f2da48cf288b1390da15fc80006cd8e644313fede67b"),
            Part(file: "Mask2FormerPerson.mlmodelc.zip.part01", bytes: 78350363, sha256: "c2a5b868eda6d5fe5a3f8ca303b8d9c807d5c8c31fa89b46be927e6b08d88b63"),
        ]),
        File(name: "DA3", bytes: 734317945, sha256: "6b4384d23145650c6c9f31efada61345cfb0574497a706f3cf632d2b74347bac", parts: [
            Part(file: "DA3.mlmodelc.zip.part00", bytes: 100000000, sha256: "0753cd24d3d6e582f4dad814c02afebc28b001598c8f1cca4e66cdc1f6b14ec4"),
            Part(file: "DA3.mlmodelc.zip.part01", bytes: 100000000, sha256: "796a871077c83d1903827667c1106c26c812a614aeb4fbd4baa6c3bd54e4ab3c"),
            Part(file: "DA3.mlmodelc.zip.part02", bytes: 100000000, sha256: "374478a34ba573a8c38d25051d548a02085d7180ffbd3a53cdb5269d89b91834"),
            Part(file: "DA3.mlmodelc.zip.part03", bytes: 100000000, sha256: "af2535e25a95d47518fdc1d17092370ca8d9c239fa49487d7f369b16df47eaf4"),
            Part(file: "DA3.mlmodelc.zip.part04", bytes: 100000000, sha256: "3bf7ee16e804e0c11bd2c9b424b28560ad9d2969c556ba4743f1a337d050ea83"),
            Part(file: "DA3.mlmodelc.zip.part05", bytes: 100000000, sha256: "7b668e72b181e0ab1accc063cc0bf3791989681c7a6f84ae39ff6f98848ef8c3"),
            Part(file: "DA3.mlmodelc.zip.part06", bytes: 100000000, sha256: "cb036f8d781f54d62ca4258c09c0b6b202df1d332aa847b1346ebdf9589c3c13"),
            Part(file: "DA3.mlmodelc.zip.part07", bytes: 34317945, sha256: "d6b1d6e523c0eead8d25882b8c5b8c6f01c6a70e68d8b3b319a7c14829f8e8f8"),
        ]),
    ]
}
