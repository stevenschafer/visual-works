import XCTest

final class VisualWorksUITests: XCTestCase {
    @MainActor
    func testGenerateEnablesSave() {
        let app = XCUIApplication()
        app.launch()
        let generate = app.buttons["Generate painting"]
        let save = app.buttons["Save painting"]
        XCTAssertTrue(generate.waitForExistence(timeout: 10))
        XCTAssertFalse(save.isEnabled)
        generate.tap()
        XCTAssertTrue(save.wait(for: \.isEnabled, toEqual: true, timeout: 30))
    }
}
