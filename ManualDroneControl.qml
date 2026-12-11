import QtQuick 6.5
import QtQuick.Controls 6.4
import QtQuick.Layouts 1.15
import QtQuick.Window 2.15
import QtQuick3D 6.7
import "cameraview"

// Manual Drone Control tab.
//
// Same shape as the Manual NAO Control tab: controls with a connection badge and
// state-aware tiles on the left, the 3D preview in the middle (follow camera,
// hardware address panel), camera + session + telemetry on the right.  Every
// command goes through the `drone` context object (drone_services/qt_drone.py),
// which forwards it to the Tello worker in GUI5.py or, in "Simulation only",
// just animates the preview.  Voice commands use the same recognizer as the NAO tab.
Rectangle {
    id: root
    objectName: "droneControlView"
    color: "#718399"

    readonly property color buttonBg: "#242c4d"
    readonly property color buttonBgInAction: "#191f35"
    readonly property color buttonBorder: "#3a4a62"
    readonly property int  buttonRadius: 10
    property int logCount: 0

    onVisibleChanged: if (!visible) drone.voice.cancel()

    // the preview mirrors what the aircraft (or the simulation) is doing
    Connections {
        target: drone
        function onCommandStarted(action, distance) { droneScene.animate(action, distance) }
    }

    // flight log from the backend, newest first; render new entries with a timestamp
    Connections {
        target: backend
        function onFlightLogUpdated(logList) {
            var fresh = logList.length - root.logCount
            if (fresh < 0) { consoleLog.clear(); fresh = logList.length }
            for (var i = fresh - 1; i >= 0; i--) root.appendLog(logList[i])
            root.logCount = logList.length
        }
    }

    function appendLog(message) {
        var lines = consoleLog.text.split("\n")
        if (lines.length > 150) consoleLog.text = lines.slice(-100).join("\n")
        consoleLog.append(new Date().toLocaleTimeString() + "  " + message)
    }

    function reading(key, decimals) {
        var item = drone.telemetry[key]
        if (!item || item.value === undefined || item.value === null) return "Unavailable"
        return Number(item.value).toFixed(decimals === undefined ? 1 : decimals) + " " + item.unit
    }

    // may this action be sent right now?
    function canSend(action) {
        if (drone.pending) return false
        switch (action) {
        case "connect": return !drone.connected
        case "takeoff": return drone.connected && !drone.flying
        case "land":    return drone.connected && drone.flying
        case "stream":  return drone.hardwareConnected
        case "stop":    return drone.connected && (drone.busy || drone.queued > 0 || drone.flying)
        default:        return drone.connected && drone.flying
        }
    }

    component ConnectionBadge: Rectangle {
        implicitWidth: badgeRow.implicitWidth + 18
        implicitHeight: 28
        radius: 14
        color: drone.hardwareConnected ? "#234d3c" : drone.simulationOnly ? "#3d4a6b" : "#485767"
        border.color: drone.hardwareConnected ? "#69ca8b" : drone.simulationOnly ? "#8ec5ff" : "#a9b7c6"
        Row {
            id: badgeRow
            anchors.centerIn: parent
            spacing: 6
            Rectangle {
                width: 9; height: 9; radius: 5
                anchors.verticalCenter: parent.verticalCenter
                color: drone.hardwareConnected ? "#6ce492" : drone.simulationOnly ? "#8ec5ff" : "#bdc6d0"
            }
            Label {
                text: drone.pending ? "Connecting…" : drone.hardwareConnected ? "Connected"
                                    : drone.simulationOnly ? "Simulation" : "Disconnected"
                color: "white"
                font.pixelSize: 12
            }
        }
    }

    // one control tile: icon (GUI_Pics/<icon>.png) or a text glyph, a label, and the action it sends
    component ControlTile: Rectangle {
        id: tile
        property string action: ""
        property string label: ""
        property string icon: ""
        property string glyph: ""
        property color glyphColor: "#76ff03"
        property color baseColor: root.buttonBg
        property color activeColor: root.buttonBgInAction
        readonly property bool selected: tile.action !== "" && drone.currentAction === tile.action
        readonly property bool usable: root.canSend(tile.action)
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumWidth: 0
        radius: root.buttonRadius
        color: tileArea.pressed || (tileArea.containsMouse && tile.usable) ? tile.activeColor : tile.baseColor
        opacity: tile.usable ? 1 : 0.45
        border.color: tile.selected ? "yellow" : root.buttonBorder
        border.width: tile.selected ? 2 : 1
        Behavior on opacity { NumberAnimation { duration: 150 } }

        Item {
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.top: parent.top
            anchors.topMargin: parent.height * 0.10
            width: parent.width * 0.6
            height: parent.height * 0.55
            Image {
                visible: tile.icon !== ""
                anchors.fill: parent
                fillMode: Image.PreserveAspectFit
                source: tile.icon !== "" ? "GUI_Pics/" + tile.icon + ".png" : ""
            }
            Text {
                visible: tile.icon === ""
                text: tile.glyph
                font.bold: true
                color: tile.glyphColor
                font.pixelSize: parent.height * 0.8
                anchors.centerIn: parent
            }
        }
        Text {
            text: tile.label
            font.bold: true
            color: "white"
            font.pixelSize: Math.max(9, Math.min(13, parent.height * 0.12))
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 6
            width: parent.width - 6
            horizontalAlignment: Text.AlignHCenter
            elide: Text.ElideRight
        }
        MouseArea {
            id: tileArea
            anchors.fill: parent
            hoverEnabled: true
            enabled: tile.usable
            cursorShape: Qt.PointingHandCursor
            onClicked: tile.action === "stop" ? drone.stop() : drone.send(tile.action)
        }
    }

    component Spacer: Item { Layout.fillWidth: true; Layout.fillHeight: true; Layout.minimumWidth: 0 }

    RowLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 10

        // ====================================
        // ==== Left - drone controls =========
        // ====================================
        Rectangle {
            id: controlsPanel
            Layout.preferredWidth: parent.width * 0.36
            Layout.minimumWidth: 380
            Layout.fillHeight: true
            color: "transparent"

            ColumnLayout {
                anchors.fill: parent
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    Label {
                        text: "Tello Manual Control"
                        color: "white"
                        font.pixelSize: 18
                        font.bold: true
                        Layout.fillWidth: true
                    }
                    ConnectionBadge { }
                }

                // ---- control pad: 5 x 5 --------------------------------------
                GridLayout {
                    id: pad
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.preferredHeight: controlsPanel.height * 0.52
                    columns: 5
                    rowSpacing: 4
                    columnSpacing: 4

                    // row 0: Home · Up · STOP
                    ControlTile { action: "go_home"; label: "Home"; icon: "home" }
                    Spacer { }
                    ControlTile { action: "up"; label: "Up"; icon: "up" }
                    Spacer { }
                    ControlTile {
                        objectName: "droneStopButton"
                        action: "stop"
                        label: drone.busy ? "STOPPING…" : "STOP"
                        glyph: "■"
                        glyphColor: "white"
                        baseColor: "#b3202c"
                        activeColor: "#8f1d26"
                    }

                    // row 1: Flip Forward · Forward · Flip Right
                    Spacer { }
                    ControlTile { action: "flip_forward"; label: "Flip Forward"; glyph: "↻" }
                    ControlTile { action: "forward"; label: "Forward"; icon: "forward" }
                    ControlTile { action: "flip_right"; label: "Flip Right"; glyph: "⟳" }
                    Spacer { }

                    // row 2: Turn Left · Left · Stream · Right · Turn Right
                    ControlTile { action: "turn_left"; label: "Turn Left"; icon: "turnLeft" }
                    ControlTile { action: "left"; label: "Left"; icon: "left" }
                    ControlTile { action: "stream"; label: "Stream"; icon: "stream" }
                    ControlTile { action: "right"; label: "Right"; icon: "right" }
                    ControlTile { action: "turn_right"; label: "Turn Right"; icon: "turnRight" }

                    // row 3: Flip Back · Back · Flip Left
                    Spacer { }
                    ControlTile { action: "flip_back"; label: "Flip Back"; glyph: "↺" }
                    ControlTile { action: "backward"; label: "Back"; icon: "back" }
                    ControlTile { action: "flip_left"; label: "Flip Left"; glyph: "⟲" }
                    Spacer { }

                    // row 4: Connect · Down · Takeoff · Land
                    ControlTile { action: "connect"; label: "Connect"; icon: "connect" }
                    Spacer { }
                    ControlTile { action: "down"; label: "Down"; icon: "down" }
                    ControlTile { action: "takeoff"; label: "Takeoff"; icon: "takeoff" }
                    ControlTile { action: "land"; label: "Land"; icon: "land" }
                }

                // ---- voice ------------------------------------------------------
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    Button {
                        objectName: "droneVoiceSpeak"
                        text: drone.voice.listening ? "Listening…" : "Speak Command"
                        Layout.fillWidth: true
                        Layout.preferredHeight: 40
                        enabled: drone.connected && !drone.pending && !drone.voice.listening
                        onClicked: drone.voice.start()
                        background: Rectangle {
                            radius: 10
                            color: parent.down ? "#0a5fb4" : "#087bea"
                            opacity: parent.enabled ? 1 : 0.5
                        }
                        contentItem: Text {
                            text: parent.text; color: "white"; font.bold: true; font.pixelSize: 13
                            horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
                        }
                    }
                    Button {
                        objectName: "droneVoiceCancel"
                        text: "Cancel Listening"
                        Layout.fillWidth: true
                        Layout.preferredHeight: 40
                        enabled: drone.voice.listening
                        onClicked: drone.voice.cancel()
                        background: Rectangle {
                            radius: 10
                            color: parent.down ? "#c5d0dd" : "#dce5f0"
                            opacity: parent.enabled ? 1 : 0.5
                        }
                        contentItem: Text {
                            text: parent.text; color: "#182b40"; font.bold: true; font.pixelSize: 13
                            horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
                        }
                    }
                }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: "white"
                    font.pixelSize: 12
                    text: drone.voice.status +
                          (drone.voice.heard ? "\nHeard: " + drone.voice.heard + " (confidence " + drone.voice.confidence + ")" : "")
                    ToolTip.visible: voiceHelp.containsMouse
                    ToolTip.text: drone.voicePhrases.join(", ")
                    MouseArea { id: voiceHelp; anchors.fill: parent; hoverEnabled: true }
                }

                // ---- flight log -------------------------------------------------
                RowLayout {
                    Layout.fillWidth: true
                    Label { text: "Flight log"; color: "white"; font.bold: true; Layout.fillWidth: true }
                    Button {
                        objectName: "droneConsoleClear"
                        text: "Clear"
                        implicitHeight: 28
                        enabled: consoleLog.length > 0
                        onClicked: consoleLog.clear()
                    }
                    Button {
                        objectName: "droneConsoleCopy"
                        text: "Copy Log"
                        implicitHeight: 28
                        enabled: consoleLog.length > 0
                        onClicked: { consoleLog.selectAll(); consoleLog.copy(); consoleLog.deselect() }
                    }
                }
                ScrollView {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 110
                    TextArea {
                        id: consoleLog
                        objectName: "droneConsole"
                        readOnly: true
                        wrapMode: TextEdit.Wrap
                        font.pixelSize: 12
                        color: "white"
                        background: Rectangle { color: "#101820"; radius: 6 }
                    }
                }
            }
        }

        // ====================================
        // ==== Centre - 3D preview ===========
        // ====================================
        Item {
            Layout.fillWidth: true
            Layout.minimumWidth: 280
            Layout.fillHeight: true

            DroneScene {
                id: droneScene
                anchors.fill: parent
                linked: drone.connected
                onLog: function (message) { console.log("[DroneScene]", message) }
            }

            CheckBox {
                id: followDroneCheck
                objectName: "droneFollowCamera"
                anchors.left: parent.left
                anchors.leftMargin: 12
                anchors.bottom: departureLabel.top
                anchors.bottomMargin: 2
                text: "Follow drone"
                checked: true
                palette.windowText: "white"
                onCheckedChanged: droneScene.followDrone = checked
            }
            Label {
                id: departureLabel
                anchors.left: parent.left
                anchors.bottom: parent.bottom
                anchors.margins: 12
                text: "Initial departure: take-off pad."
                color: "white"
                font.pixelSize: 11
            }

            // hardware address, bottom-right (the Tello's own Wi-Fi uses 192.168.10.1)
            Rectangle {
                objectName: "droneHardwareConnectionPanel"
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                anchors.margins: 12
                width: Math.min(215, parent.width - 24)
                height: hardwareFields.implicitHeight + 24
                color: "#242c4d"
                radius: 8
                border.color: "#3a4a6d"
                ColumnLayout {
                    id: hardwareFields
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 12
                    spacing: 8
                    Label { text: "Tello Connection"; font.bold: true; color: "white" }
                    RowLayout {
                        Layout.fillWidth: true
                        Label { text: "IP:"; color: "white" }
                        TextField {
                            id: hardwareIp
                            objectName: "droneHardwareIp"
                            text: drone.host
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            font.pixelSize: 12
                            selectByMouse: true
                            enabled: !drone.hardwareConnected && !drone.pending
                            validator: RegularExpressionValidator { regularExpression: /^(\d{1,3}\.){3}\d{1,3}$/ }
                        }
                    }
                    Button {
                        objectName: "droneHardwareConnectButton"
                        text: drone.pending ? "Connecting…" : drone.hardwareConnected ? "Disconnect" : "Connect"
                        Layout.fillWidth: true
                        enabled: !drone.pending && !drone.simulationOnly && (drone.hardwareConnected || hardwareIp.acceptableInput)
                        onClicked: drone.hardwareConnected ? drone.disconnectHardware() : drone.connectHardware(hardwareIp.text)
                    }
                    Label {
                        text: drone.simulationOnly ? "Simulation only: switch the session to\nTello hardware to connect."
                                                   : "Join the drone's Wi-Fi first.\nDefault address 192.168.10.1."
                        Layout.fillWidth: true
                        wrapMode: Text.Wrap
                        font.pixelSize: 11
                        color: "#d6deee"
                    }
                }
            }
        }

        // ====================================
        // ==== Right - camera, session, telemetry
        // ====================================
        Rectangle {
            Layout.preferredWidth: parent.width * 0.27
            Layout.minimumWidth: 270
            Layout.fillHeight: true
            color: "#233747"
            radius: 10
            ScrollView {
                id: sidebarScroll
                anchors.fill: parent
                anchors.margins: 12
                clip: true
                contentWidth: availableWidth
                ColumnLayout {
                    width: sidebarScroll.availableWidth
                    spacing: 10

                    CameraView {
                        id: cameraPanel
                        Layout.fillWidth: true
                        Layout.preferredHeight: Math.max(400, root.height * 0.5)
                        // "cameraController" is the context property set in GUI5.py
                        controller: cameraController
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Label { text: "Drone session"; color: "white"; font.pixelSize: 15 }
                        ComboBox {
                            id: sessionMode
                            objectName: "droneSessionSelector"
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            model: ["Tello hardware", "Simulation only"]
                            currentIndex: drone.simulationOnly ? 1 : 0
                            enabled: !drone.hardwareConnected && !drone.pending
                            onActivated: drone.setSimulationOnly(currentIndex === 1)
                        }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Button {
                            objectName: "droneSessionConnectButton"
                            Layout.fillWidth: true
                            text: drone.simulationOnly ? "Simulation active"
                                : drone.pending ? "Connecting…" : drone.hardwareConnected ? "Disconnect" : "Connect drone"
                            enabled: !drone.pending && !drone.simulationOnly
                            onClicked: drone.hardwareConnected ? drone.disconnectHardware() : drone.connectHardware(hardwareIp.text)
                        }
                        ColumnLayout {
                            spacing: 3
                            Label { text: "Status"; color: "white"; Layout.alignment: Qt.AlignHCenter }
                            ConnectionBadge { }
                        }
                    }
                    Label {
                        visible: drone.simulationOnly
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        color: "white"
                        font.pixelSize: 12
                        text: "Commands animate the 3D preview only. Nothing is sent to an aircraft."
                    }
                    Label { text: "State: " + drone.statusText; color: "white" }
                    Button {
                        id: telemetryToggle
                        objectName: "droneTelemetryToggle"
                        Layout.fillWidth: true
                        checkable: true
                        checked: true
                        text: (checked ? "▾  " : "▸  ") + "Telemetry"
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        visible: telemetryToggle.checked
                        spacing: 8
                        Label {
                            text: "Preview position (cm):\nX: " + Math.round(droneScene.posX) +
                                  "  Z: " + Math.round(droneScene.posZ) +
                                  "  Alt: " + Math.round(droneScene.altitude) +
                                  "\nHeading: " + droneScene.headingDeg + " deg"
                            color: "white"
                        }
                        Label { text: "Aircraft telemetry"; color: "#d0ec8b"; font.bold: true }
                        Label { text: "Battery: " + root.reading("battery", 0); color: "white" }
                        Label { text: "Height: " + root.reading("height", 0); color: "white" }
                        Label { text: "Flight time: " + root.reading("flight_time", 0); color: "white" }
                        Label { text: "Temperature: " + root.reading("temperature", 0); color: "white" }
                        Label { text: "Barometer: " + root.reading("barometer"); color: "white" }
                        Label { text: "Ground distance (ToF): " + root.reading("tof", 0); color: "white" }
                        Label { text: "Speed: " + root.reading("speed"); color: "white" }
                        Label { text: "Attitude (deg)"; color: "white" }
                        Label {
                            text: "Pitch: " + root.reading("pitch", 0) + "\nRoll: " + root.reading("roll", 0) +
                                  "\nYaw: " + root.reading("yaw", 0)
                            color: "white"
                        }
                        Label {
                            text: drone.hardwareConnected ? "Readings from the Tello state stream, once a second."
                                                          : "Readings arrive once a Tello is connected."
                            color: "white"
                            font.pixelSize: 11
                            Layout.fillWidth: true
                            wrapMode: Text.Wrap
                        }
                    }
                }
            }
        }
    }
}
