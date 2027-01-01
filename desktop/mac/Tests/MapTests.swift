import AppKit
import Foundation
import Testing

@testable import Client
@testable import Map

private let size = CGSize(width: 1000, height: 700)

@Test func zoomingHoldsThePointUnderTheFingers() {
    let camera = Camera(center: CGPoint(x: 40, y: -20), scale: 0.7)
    let point = CGPoint(x: 210, y: 630)
    let before = camera.world(point, in: size)
    let after = camera.zoomed(to: 5, at: point, in: size).world(point, in: size)
    #expect(abs(before.x - after.x) < 1e-9 && abs(before.y - after.y) < 1e-9)
}

@Test func aJourneyStartsAndEndsWhereItShould() {
    let start = Camera(center: .zero, scale: 0.5)
    for end in [
        Camera(center: CGPoint(x: 300, y: 80), scale: 12),
        Camera(center: CGPoint(x: 300, y: 80), scale: 0.5),
    ] {
        #expect(start.toward(end, 0) == start)
        let there = start.toward(end, 1)
        #expect(abs(there.center.x - end.center.x) < 1e-6)
        #expect(abs(there.scale - end.scale) < 1e-6)
    }
}

@Test func aProjectIsReadWithFieldsTheAppDoesNotKnow() throws {
    let message = """
        {"type":"map","name":"a","missing":0,"later":true,
         "links":[{"from":"x","to":"y","new":true}],
         "parts":[{"id":"x","name":"x","lines":9,"frame":[0,0,200,100],"files":[
           {"id":"x/a.rs","name":"a.rs","lines":9,"change":{"added":2,"removed":1},"gone":false,
            "frame":[0,0,0.5,1]}]}]}
        """
    guard case .map(let project, nil)? = Message(line: Data(message.utf8)) else {
        Issue.record("not a map")
        return
    }
    #expect(project.change.files == 1)
    #expect(project.parts[0].files[0].change == Change(added: 2, removed: 1))
}

@Test func whatIsPointedAtIsTheFileThere() {
    let half = CGRect(x: 0, y: 0, width: 0.5, height: 1)
    let files = [
        File(id: "a", name: "a", lines: 1, frame: Frame(half)),
        File(id: "b", name: "b", lines: 1, frame: Frame(half.offsetBy(dx: 0.5, dy: 0))),
    ]
    let frame = Frame(CGRect(x: 100, y: 0, width: 200, height: 100))
    let part = Part(id: "p", name: "p", lines: 2, frame: frame, files: files)
    let project = Project(name: "a", parts: [part], links: [])
    #expect(Geometry.place(at: CGPoint(x: 250, y: 50), in: project) == Place(part: 0, file: 1))
    #expect(Geometry.place(at: CGPoint(x: 101, y: 50), in: project) == Place(part: 0))
    #expect(Geometry.place(at: .zero, in: project) == nil)
}

@MainActor
@Test func followingImportsRestoresTheViewAndBranchesFromHistory() throws {
    let map = MapView(layers: [LinksLayer(), AttentionLayer()])
    map.frame = CGRect(origin: .zero, size: size)
    let files = ["a.ts", "b.ts", "c.ts"].enumerated().map { index, id in
        File(
            id: id, name: id, lines: 1,
            frame: Frame(CGRect(x: CGFloat(index) / 3, y: 0, width: 1.0 / 3, height: 1)))
    }
    let part = Part(
        id: "", name: "top", lines: 3, frame: Frame(CGRect(origin: .zero, size: size)), files: files)
    map.show(Project(name: "web", parts: [part], links: [], uses: [["a.ts", "b.ts"], ["a.ts", "c.ts"]]))
    map.go(to: "a.ts")
    let before = map.camera
    let links = try #require(map.links)
    map.go(to: try #require(links.uses("a.ts").first))
    #expect(map.id(of: map.selected) == "b.ts")
    #expect(links.usedBy("b.ts") == ["a.ts"])
    map.goBack()
    #expect(map.camera == before)
    #expect(map.id(of: map.selected) == "a.ts")
    map.goForward()
    #expect(map.id(of: map.selected) == "b.ts")
    map.goBack()
    map.go(to: "c.ts")
    #expect(!map.canGoForward)
    map.showAll(nil)
    #expect(map.fitted && map.selected == nil)
    map.goBack()
    #expect(map.id(of: map.selected) == "c.ts")
}

@MainActor
@Test func aDoubleClickGoesInAndEscapeComesBackOut() throws {
    let whole = Frame(CGRect(x: 0, y: 0, width: 1, height: 1))
    let part = { (name: String, x: CGFloat) in
        Part(
            id: name, name: name, lines: 1,
            frame: Frame(CGRect(x: x, y: 0, width: 200, height: 150)),
            files: [File(id: name, name: name, lines: 1, frame: whole)])
    }
    let map = MapView(layers: [LinksLayer(), PartsLayer(), ChangesLayer(), AttentionLayer()])
    map.frame = CGRect(origin: .zero, size: size)
    map.show(Project(name: "a", parts: [part("a", 0), part("b", 1000)], links: []))
    let all = map.camera

    let middle = map.camera.screen(CGRect(x: 1100, y: 75, width: 0, height: 0), in: size).origin
    // Without a window, a place in one is a place in the view from below.
    let click = try #require(
        NSEvent.mouseEvent(
            with: .leftMouseUp, location: map.convert(middle, to: nil), modifierFlags: [],
            timestamp: 0, windowNumber: 0, context: nil, eventNumber: 0, clickCount: 2,
            pressure: 0))
    map.mouseDown(with: click)
    map.mouseUp(with: click)
    #expect(map.selected == Place(part: 1))
    #expect(abs(map.camera.center.x - 1100) < 1 && map.camera.scale > all.scale)

    map.cancelOperation(nil)
    #expect(map.selected == nil)
    #expect(map.camera == all)
}
