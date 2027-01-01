import Foundation
import Testing

@testable import Dwim

private let folders = ["a", "b", "c", "d", "e", "f"].map { URL(filePath: "/work/\($0)") }

@MainActor
@Test func newRequestsHaveNoImplicitDestination() {
    let start = StartingPoint()
    start.offer(folders)
    #expect(start.folder == nil)
    start.step(1)
    #expect(start.folder == folders.first)
    start.text = "draft"
    start.newRequest()
    start.offer(Array(folders.reversed()))
    #expect(start.folder == nil)
    #expect(start.text == "draft")
}

@MainActor
@Test func aDraftStaysWithTheProjectPickedForIt() {
    let start = StartingPoint()
    start.offer(Array(folders.prefix(2)))
    start.text = "fix it"
    let other = URL(filePath: "/elsewhere/new")
    start.pick(other)
    // Another project was used since, and Welcome is shown again.
    start.offer(folders)
    #expect(start.folder == other)
    #expect(start.projects.contains(other))
    #expect(start.text == "fix it")
}

@MainActor
@Test func whatIsWrittenAfterSendingIsNotLost() {
    let start = StartingPoint()
    start.text = "fix it "
    let sent = start.written
    start.text = "something else"
    start.clear(sent)
    #expect(start.text == "something else")
    start.clear(start.written)
    #expect(start.text.isEmpty)
}

@MainActor
@Test func theSameFolderIsOfferedOnce() {
    let start = StartingPoint()
    start.offer([URL(filePath: "/work/a/"), URL(filePath: "/work/a"), folders[1]])
    #expect(start.projects.count == 2)
    start.pick(URL(filePath: "/work/a"))
    #expect(start.projects.count == 2)
}

@MainActor
@Test func arrowsStopAtTheEndsOfTheList() {
    let start = StartingPoint()
    start.step(1)
    #expect(start.folder == nil)
    start.offer(Array(folders.prefix(2)))
    start.step(-1)
    #expect(start.folder == folders[0])
    start.step(1)
    start.step(1)
    #expect(start.folder == folders[1])
}
