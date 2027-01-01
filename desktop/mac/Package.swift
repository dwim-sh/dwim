// swift-tools-version: 6.0
import PackageDescription

// Each folder is a module, so that what one may know of another is what is
// written here: the map draws a project and knows nothing of the core, the
// agent or the window it is in.
let package = Package(
    name: "Dwim",
    platforms: [.macOS(.v15)],
    targets: [
        .target(name: "Theme", path: "Theme"),
        .target(name: "Client", dependencies: ["Theme"], path: "Client"),
        .target(name: "Map", dependencies: ["Client", "Theme"], path: "Map"),
        .target(name: "Code", dependencies: ["Client", "Map", "Theme"], path: "Code"),
        .executableTarget(
            name: "Dwim", dependencies: ["Client", "Code", "Map", "Theme"], path: "App"),
        .testTarget(
            name: "Tests", dependencies: ["Client", "Code", "Dwim", "Map", "Theme"], path: "Tests"),
    ]
)
