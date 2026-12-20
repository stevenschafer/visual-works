# Visual Works

Visual Works makes small abstract paintings on an iPhone or iPad. The SwiftUI app and its Home Screen widget each run two bundled Core ML models locally.

## Make a painting

1. Open `VisualWorks.xcodeproj` with Xcode 26.4 or later. Select the VisualWorks scheme and an iOS 26.4 or later simulator.
2. Run the app, choose an aspect ratio, and tap the sparkles to generate a painting. Tap Save to add it to Photos.
3. To run on a device, choose your own signing team and unique bundle identifiers for the app and widget. Keep the widget’s identifier prefixed with the app’s identifier.

The widget appears as **Dream Art**. It creates its own painting when WidgetKit requests a timeline. iOS controls the refresh schedule.

## How it works

A DCGAN trained on abstract paintings turns 100 random values into a 64 × 64 image. Real-ESRGAN enlarges the image to 256 × 256. The app crops the result to the selected aspect ratio.

Both model packages are in `Models/`. The app and widget make no network requests and require no accounts, API keys, external package dependencies or model downloads. Training data and training tools are excluded. The app writes to Photos only when you tap Save. Your device’s Photos sync settings apply to saved images.

Run **Product → Test** to check both model stages and the Generate and Save controls in the simulator.

## Credits

Inspired by the work of Robbie Barrat. The upscaler uses the Real-ESRGAN x4 weights from Sberbank AI, converted to Core ML. See [the upstream notice](RealESRGAN-LICENSE.txt) for the BSD 3-Clause license. The app source is available under the [MIT license](LICENSE).
