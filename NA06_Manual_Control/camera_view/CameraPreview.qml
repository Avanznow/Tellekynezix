import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import QtMultimedia

Rectangle {
    id: panel
    implicitHeight: 420
    color: "#2c3e50"
    property var cameraController
    onVisibleChanged: { if (!visible && cameraController) cameraController.stop() }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 8
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: "#11161a"
            clip: true
            VideoOutput {
                id: preview
                objectName: "naoPreviewVideo"
                anchors.fill: parent
                fillMode: VideoOutput.PreserveAspectFit
                visible: panel.cameraController.active && panel.cameraController.hasFrame
                Component.onCompleted: panel.cameraController.attachOutput(preview)
            }
            Label {
                anchors.centerIn: parent
                text: panel.cameraController.active ? "Starting camera..." : "Camera stopped\nClick Start Stream to preview"
                horizontalAlignment: Text.AlignHCenter
                width: Math.max(0, parent.width - 24)
                wrapMode: Text.WordWrap
                color: "#c0cadd"
                visible: !panel.cameraController.hasFrame
            }
        }
        Label { text: "CAMERA VIEW"; color: "white"; font.bold: true; Layout.alignment: Qt.AlignHCenter }
        ComboBox {
            id: sourceSelector
            objectName: "naoPreviewSource"
            Layout.fillWidth: true
            model: ["Local webcam", "Test video", "Remote NAO camera"]
            enabled: !panel.cameraController.active
            onActivated: panel.cameraController.chooseSource(["webcam", "video", "remote"][currentIndex])
        }
        ComboBox {
            objectName: "naoPreviewCameraSelector"
            Layout.fillWidth: true
            visible: sourceSelector.currentIndex === 0
            model: panel.cameraController.cameras
            currentIndex: panel.cameraController.selectedCameraIndex
            displayText: count > 0 && currentIndex >= 0 ? currentText : "No webcam selected"
            enabled: !panel.cameraController.active && count > 0
            onActivated: panel.cameraController.chooseCamera(currentIndex)
        }
        Button {
            text: "Choose video..."
            visible: sourceSelector.currentIndex === 1
            enabled: !panel.cameraController.active
            Layout.fillWidth: true
            onClicked: videoFile.open()
        }
        RowLayout {
            visible: sourceSelector.currentIndex === 2
            Layout.fillWidth: true
            TextField {
                id: remoteCameraHost
                objectName: "naoCameraRemoteHost"
                text: "127.0.0.1"
                placeholderText: "Camera service host"
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                enabled: !panel.cameraController.active
            }
            TextField {
                id: remoteCameraPort
                objectName: "naoCameraRemotePort"
                text: "8766"
                placeholderText: "Port"
                Layout.preferredWidth: 65
                validator: IntValidator { bottom: 1; top: 65535 }
                enabled: !panel.cameraController.active
            }
        }
        Label {
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            text: panel.cameraController.sourceLabel
            color: "white"
        }
        Label { text: panel.cameraController.frameInfo; color: "white"; Layout.fillWidth: true }
        Label {
            text: panel.cameraController.status
            color: "white"
            wrapMode: Text.WordWrap
            Layout.fillWidth: true
        }
        RowLayout {
            Layout.fillWidth: true
            Button {
                objectName: "naoCameraStartButton"
                text: "Start Stream"
                Layout.fillWidth: true
                enabled: !panel.cameraController.active
                onClicked: {
                    if (sourceSelector.currentIndex !== 2 ||
                        (remoteCameraPort.acceptableInput &&
                         panel.cameraController.configureRemote(remoteCameraHost.text, Number(remoteCameraPort.text))))
                        panel.cameraController.start()
                }
            }
            Button {
                objectName: "naoCameraStopButton"
                text: "Stop Stream"
                Layout.fillWidth: true
                enabled: panel.cameraController.active
                onClicked: panel.cameraController.stop()
            }
            Button {
                objectName: "naoCameraCaptureButton"
                text: "Capture"
                Layout.fillWidth: true
                enabled: panel.cameraController.active && panel.cameraController.hasFrame
                onClicked: { if (panel.cameraController.prepareCapture()) captureFile.open() }
            }
        }
        RowLayout {
            Layout.fillWidth: true
            Button {
                objectName: "naoCameraEvaluateButton"
                text: "Evaluate 5 min"
                Layout.fillWidth: true
                enabled: sourceSelector.currentIndex === 2 && panel.cameraController.active &&
                         panel.cameraController.hasFrame && !panel.cameraController.evaluation.recording
                onClicked: panel.cameraController.startEvaluation()
            }
            Button {
                objectName: "naoCameraEndEvaluationButton"
                text: "End"
                enabled: panel.cameraController.evaluation.recording
                onClicked: panel.cameraController.evaluation.finish()
            }
            Button {
                objectName: "naoCameraExportEvaluationButton"
                text: "Export"
                enabled: panel.cameraController.evaluation.hasReport
                onClicked: evaluationFolder.open()
            }
        }
        Label {
            text: panel.cameraController.evaluation.status
            color: "white"
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            font.pixelSize: 11
        }
    }
    FolderDialog {
        id: evaluationFolder
        title: "Choose camera evaluation export folder"
        onAccepted: panel.cameraController.evaluation.exportTo(selectedFolder)
    }
    FileDialog {
        id: videoFile
        title: "Choose a local test video"
        nameFilters: ["Video files (*.mp4 *.avi *.mov *.mkv *.webm)", "All files (*)"]
        onAccepted: panel.cameraController.chooseVideo(selectedFile)
    }
    FileDialog {
        id: captureFile
        title: "Save preview frame"
        fileMode: FileDialog.SaveFile
        nameFilters: ["PNG image (*.png)"]
        defaultSuffix: "png"
        onAccepted: panel.cameraController.capture(selectedFile)
        onRejected: panel.cameraController.cancelCapture()
    }
}
