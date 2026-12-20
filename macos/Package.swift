// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "DuplexVoiceApp",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "DuplexVoiceCore",
            targets: ["DuplexVoiceCore"]
        ),
        .executable(
            name: "DuplexVoiceApp",
            targets: ["DuplexVoiceApp"]
        ),
    ],
    targets: [
        .target(
            name: "DuplexVoiceCore",
            path: "Sources/DuplexVoiceCore"
        ),
        .executableTarget(
            name: "DuplexVoiceApp",
            dependencies: ["DuplexVoiceCore"],
            path: "Sources/DuplexVoiceApp"
        ),
        .testTarget(
            name: "DuplexVoiceCoreTests",
            dependencies: ["DuplexVoiceCore"],
            path: "Tests/DuplexVoiceCoreTests"
        ),
    ]
)
