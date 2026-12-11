import QtQuick 2.15
import QtQuick.Controls 2.15
import QtQuick.Layouts 1.15
import QtQuick.Dialogs

// Live view from the Tello.  Two sources: the forward 720p colour camera and the
// downward-facing bird's-eye camera (320x240 greyscale, Tello EDU / Tello TT).
// The aircraft streams one camera at a time, so the switch re-points the stream.
// Without a drone the panel runs a test feed (webcam, a video file or a synthetic
// pattern); "Evaluate 5 min" records delivery statistics like the NAO camera panel.
Rectangle {
    id: cameraViewRoot
    width: 400
    height: 300
    color: "#2C3E50"
    border.color: "#34495E"
    border.width: 2
    radius: 10

    // CameraController from cameraview/camera_controller.py
    property var controller: null
    property bool streaming: false
    property string direction: "forward"       // "forward" | "down"
    property string lastFrame: ""
    property int framesReceived: 0
    property bool testFeed: false

    readonly property bool birdsEye: direction === "down"

    Connections {
        target: cameraViewRoot.controller
        ignoreUnknownSignals: true
        function onFrameReady(data) {
            cameraViewRoot.lastFrame = data
            cameraViewRoot.framesReceived += 1
        }
        function onStreamStatusChanged(on) {
            cameraViewRoot.streaming = on
            if (!on) {
                cameraViewRoot.lastFrame = ""
                cameraViewRoot.framesReceived = 0
            }
        }
        function onCameraDirectionChanged(dir) {
            cameraViewRoot.direction = dir
        }
        function onTestFeedChanged(on) {
            cameraViewRoot.testFeed = on
        }
        function onLogMessage(msg) {
            console.log("[CameraController]", msg)
        }
    }

    function selectDirection(dir) {
        if (controller && controller.set_camera_direction)
            controller.set_camera_direction(dir)
        else
            direction = dir
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        // Header
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 40
            color: "#34495E"
            radius: 5

            Text {
                anchors.centerIn: parent
                text: cameraViewRoot.birdsEye ? "BIRD'S-EYE VIEW" : "CAMERA VIEW"
                font.pixelSize: 16
                font.bold: true
                color: "white"
            }
        }

        // Forward / Bird's-eye switch
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 34
            color: "#1A252F"
            radius: 8
            border.color: "#4A5B7B"
            border.width: 1

            RowLayout {
                anchors.fill: parent
                anchors.margins: 3
                spacing: 3

                Repeater {
                    model: [
                        { label: "Forward", dir: "forward", hint: "Front 720p camera" },
                        { label: "Bird's Eye", dir: "down", hint: "Downward camera (Tello EDU / TT)" }
                    ]
                    delegate: Rectangle {
                        required property var modelData
                        readonly property bool active: cameraViewRoot.direction === modelData.dir
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: 6
                        color: active ? "#4A9D6F" : (switchArea.containsMouse ? "#3a4b6b" : "transparent")
                        Behavior on color { ColorAnimation { duration: 120 } }

                        Text {
                            anchors.centerIn: parent
                            text: modelData.label
                            font.pixelSize: 13
                            font.bold: true
                            color: active ? "white" : "#BDC3C7"
                        }

                        ToolTip.visible: switchArea.containsMouse
                        ToolTip.delay: 600
                        ToolTip.text: modelData.hint

                        MouseArea {
                            id: switchArea
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: cameraViewRoot.selectDirection(modelData.dir)
                        }
                    }
                }
            }
        }

        // Video display area
        Rectangle {
            id: videoContainer
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: "#1A252F"
            border.color: "#4A5B7B"
            border.width: 1
            radius: 5
            clip: true

            Image {
                id: videoFrame
                anchors.fill: parent
                anchors.margins: 5
                fillMode: Image.PreserveAspectFit
                source: cameraViewRoot.lastFrame
                cache: false
                asynchronous: false
                smooth: true
            }

            // crosshair + frame for the bird's-eye source
            Item {
                anchors.fill: videoFrame
                visible: cameraViewRoot.birdsEye && cameraViewRoot.lastFrame !== ""
                Rectangle { anchors.centerIn: parent; width: 1; height: parent.height * 0.25; color: "#80ffffff" }
                Rectangle { anchors.centerIn: parent; width: parent.width * 0.25; height: 1; color: "#80ffffff" }
                Rectangle { anchors.centerIn: parent; width: 36; height: 36; radius: 18; color: "transparent"; border.color: "#90ffffff"; border.width: 1 }
            }

            // Placeholder when no video
            Column {
                anchors.centerIn: parent
                spacing: 10
                visible: cameraViewRoot.lastFrame === ""

                Rectangle {
                    anchors.horizontalCenter: parent.horizontalCenter
                    width: 64
                    height: 64
                    color: "#4A5B7B"
                    radius: 32

                    Text {
                        anchors.centerIn: parent
                        text: cameraViewRoot.birdsEye ? "⬇" : "📹"
                        font.pixelSize: 30
                        color: "white"
                    }
                }

                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: cameraViewRoot.streaming ? "Waiting for frames…"
                                                   : (cameraViewRoot.birdsEye ? "Bird's-eye camera ready" : "Camera Ready")
                    font.pixelSize: 14
                    color: "#BDC3C7"
                }

                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    visible: cameraViewRoot.birdsEye
                    text: "Downward camera · 320×240 greyscale"
                    font.pixelSize: 11
                    color: "#8899AA"
                }
            }

            // source label
            Rectangle {
                anchors.top: parent.top
                anchors.left: parent.left
                anchors.margins: 10
                width: sourceLabel.width + 14
                height: 20
                radius: 4
                color: "#a0000000"
                Text {
                    id: sourceLabel
                    anchors.centerIn: parent
                    text: (cameraViewRoot.birdsEye ? "DOWN" : "FWD")
                          + (cameraViewRoot.testFeed ? "  • TEST" : (cameraViewRoot.streaming ? "  • LIVE" : ""))
                    font.pixelSize: 10
                    font.bold: true
                    color: "white"
                }
            }

            // Stream status indicator
            Rectangle {
                anchors.top: parent.top
                anchors.right: parent.right
                anchors.margins: 10
                width: 20
                height: 20
                radius: 10
                color: cameraViewRoot.testFeed ? "#F1C40F" : (cameraViewRoot.streaming ? "#2ECC71" : "#E74C3C")
                SequentialAnimation on opacity {
                    running: cameraViewRoot.streaming
                    loops: Animation.Infinite
                    NumberAnimation { to: 0.35; duration: 600 }
                    NumberAnimation { to: 1.0; duration: 600 }
                    onRunningChanged: if (!running) parent.opacity = 1
                }
            }
        }

        // Control Buttons
        RowLayout {
            Layout.fillWidth: true
            Layout.preferredHeight: 50
            spacing: 6

            Repeater {
                model: [
                    { label: "Start Stream", fn: "start_camera_stream", hint: "Live video from the Tello" },
                    { label: "Stop Stream", fn: "stop_camera_stream", hint: "Stop the drone stream or the test feed" },
                    { label: "Capture", fn: "capture_photo", hint: "Save the current frame to captures/" },
                    { label: "Test Feed", fn: "start_test_feed", hint: "No drone needed: webcam or a synthetic pattern. Switch to Bird's Eye to see the 320×240 greyscale conversion." }
                ]
                delegate: Button {
                    required property var modelData
                    Layout.fillWidth: true
                    Layout.preferredHeight: 40
                    text: modelData.label
                    ToolTip.visible: hovered
                    ToolTip.delay: 600
                    ToolTip.text: modelData.hint

                    background: Rectangle {
                        color: parent.down ? "#3A4B6B" : (modelData.fn === "start_test_feed" && cameraViewRoot.testFeed ? "#8a6d1a" : "#4A5B7B")
                        radius: 8
                        border.width: 1
                        border.color: "#3A4B6B"
                    }

                    contentItem: Text {
                        text: parent.text
                        font.pixelSize: 12
                        font.bold: true
                        color: "white"
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                        elide: Text.ElideRight
                    }

                    onClicked: {
                        if (cameraViewRoot.controller && cameraViewRoot.controller[modelData.fn])
                            cameraViewRoot.controller[modelData.fn]()
                    }
                }
            }
        }

        // Test video + delivery evaluation (same recorder as the NAO camera panel)
        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            readonly property var evaluation: cameraViewRoot.controller ? cameraViewRoot.controller.evaluation : null

            component SmallButton: Button {
                Layout.fillWidth: true
                Layout.preferredHeight: 32
                ToolTip.visible: hovered && ToolTip.text !== ""
                ToolTip.delay: 600
                background: Rectangle {
                    color: parent.down ? "#3A4B6B" : "#4A5B7B"
                    radius: 8
                    border.width: 1
                    border.color: "#3A4B6B"
                    opacity: parent.enabled ? 1 : 0.5
                }
                contentItem: Text {
                    text: parent.text
                    font.pixelSize: 11
                    font.bold: true
                    color: "white"
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                }
            }

            SmallButton {
                text: "Test Video…"
                ToolTip.text: "Loop a local video file through the panel (no drone needed)"
                enabled: !cameraViewRoot.streaming
                onClicked: testVideoDialog.open()
            }
            SmallButton {
                text: "Evaluate 5 min"
                ToolTip.text: "Record five minutes of frame delivery statistics (sizes and timing only, no pixels)"
                enabled: parent.evaluation !== null && cameraViewRoot.streaming && !parent.evaluation.recording
                onClicked: cameraViewRoot.controller.startEvaluation()
            }
            SmallButton {
                text: "End"
                Layout.fillWidth: false
                Layout.preferredWidth: 46
                enabled: parent.evaluation !== null && parent.evaluation.recording
                onClicked: parent.evaluation.finish()
            }
            SmallButton {
                text: "Export"
                Layout.fillWidth: false
                Layout.preferredWidth: 58
                ToolTip.text: "Write summary.json and events.csv to a folder"
                enabled: parent.evaluation !== null && parent.evaluation.hasReport
                onClicked: evaluationFolderDialog.open()
            }
        }
        Text {
            Layout.fillWidth: true
            text: cameraViewRoot.controller && cameraViewRoot.controller.evaluation ? cameraViewRoot.controller.evaluation.status : ""
            visible: text !== ""
            wrapMode: Text.WordWrap
            font.pixelSize: 11
            color: "#BDC3C7"
        }
    }

    FileDialog {
        id: testVideoDialog
        title: "Choose a local test video"
        nameFilters: ["Video files (*.mp4 *.avi *.mov *.mkv *.webm)", "All files (*)"]
        onAccepted: cameraViewRoot.controller.start_test_video(selectedFile)
    }
    FolderDialog {
        id: evaluationFolderDialog
        title: "Choose camera evaluation export folder"
        onAccepted: cameraViewRoot.controller.evaluation.exportTo(selectedFolder)
    }
}
