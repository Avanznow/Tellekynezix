import QtQuick 6.5
import QtQuick.Controls 6.4
import QtQuick.Layouts 1.15
import QtQuick3D 6.7
import QtQuick3D.Helpers 6.7
import "Drone.mesh"

// 3D preview of the Tello for the Manual Drone Control tab.
//
// The scene mirrors every manual command the tab sends (animate(action)) so the
// operator sees the manoeuvre even when no aircraft is linked.  Units are
// centimetres: a Tello is ~16 cm across, a movement step is 30 cm, take-off
// climbs to about 80 cm.  Drag to orbit, wheel to zoom, "Reset view" to recentre.
Rectangle {
    id: sceneRoot
    color: "#141a26"
    radius: 10
    border.color: "#3a4a62"
    border.width: 1
    clip: true

    // ---- flight state (centimetres / degrees) ---------------------------
    property real stepDistance: 30
    property real hoverHeight: 80
    property real minAltitude: 20
    property real maxAltitude: 250
    property real arenaLimit: 150
    property real heading: 0          // yaw, counter-clockwise positive
    property bool airborne: false
    property bool linked: false       // "Connect" pressed
    property bool busy: false
    property var pendingActions: []
    property string statusText: "LANDED"
    readonly property real altitude: rig.position.y
    // position for the telemetry panel (X right, Z forward of the take-off pad, in cm)
    readonly property real posX: rig.position.x
    readonly property real posZ: -rig.position.z
    readonly property real headingDeg: ((Math.round(-heading) % 360 + 360) % 360)
    // camera: glide after the drone, or stay where it was when "Follow drone" was unticked
    property bool followDrone: true
    property vector3d anchorPos: Qt.vector3d(0, 3, 0)
    onFollowDroneChanged: if (!followDrone) anchorPos = Qt.vector3d(rig.position.x, rig.position.y + 3, rig.position.z)

    signal log(string message)

    // Public entry point: the same action strings backend.doDroneTAction takes.
    // distance (cm) applies to up/down/forward/backward/left/right; omitted = one step.
    function animate(action, distance) {
        pendingActions.push({ action: action, distance: (distance === undefined || distance <= 0) ? stepDistance : distance })
        if (!busy)
            runNext()
    }

    function runNext() {
        if (pendingActions.length === 0) {
            busy = false
            return
        }
        var item = pendingActions.shift()
        busy = true
        if (!perform(item.action, item.distance))
            runNext()   // nothing to animate: go straight to the next one
    }

    // Returns true when an animation was started (its onFinished calls runNext).
    function perform(action, distance) {
        switch (action) {
        case "connect":
            statusText = airborne ? "FLYING" : "READY"
            return false
        case "stop":
            statusText = airborne ? "HOLDING" : statusText
            return false
        case "stream":
            return false
        case "takeoff":
            if (airborne) { statusText = "ALREADY FLYING"; return false }
            airborne = true
            statusText = "TAKING OFF"
            verticalAnim.to = hoverHeight
            verticalAnim.start()
            return true
        case "land":
            if (!airborne) { statusText = "ALREADY LANDED"; return false }
            statusText = "LANDING"
            landAnim.start()
            return true
        case "up":
        case "down": {
            if (!airborne) { statusText = "TAKE OFF FIRST"; return false }
            var dy = action === "up" ? distance : -distance
            var target = Math.min(maxAltitude, Math.max(minAltitude, rig.position.y + dy))
            if (target === rig.position.y) return false
            statusText = action === "up" ? "CLIMBING" : "DESCENDING"
            verticalAnim.to = target
            verticalAnim.start()
            return true
        }
        case "forward":
        case "backward":
        case "left":
        case "right": {
            if (!airborne) { statusText = "TAKE OFF FIRST"; return false }
            var h = heading * Math.PI / 180
            var fx = -Math.sin(h), fz = -Math.cos(h)       // forward (camera side)
            var rx =  Math.cos(h), rz = -Math.sin(h)       // right
            var d = distance
            var dx = 0, dz = 0
            if (action === "forward")  { dx = fx * d; dz = fz * d; moveAnim.pitch = 14; moveAnim.roll = 0 }
            if (action === "backward") { dx = -fx * d; dz = -fz * d; moveAnim.pitch = -14; moveAnim.roll = 0 }
            if (action === "right")    { dx = rx * d; dz = rz * d; moveAnim.pitch = 0; moveAnim.roll = -14 }
            if (action === "left")     { dx = -rx * d; dz = -rz * d; moveAnim.pitch = 0; moveAnim.roll = 14 }
            var nx = Math.min(arenaLimit, Math.max(-arenaLimit, rig.position.x + dx))
            var nz = Math.min(arenaLimit, Math.max(-arenaLimit, rig.position.z + dz))
            if (nx === rig.position.x && nz === rig.position.z) return false
            statusText = "MOVING " + action.toUpperCase()
            moveAnim.to = Qt.vector3d(nx, rig.position.y, nz)
            moveAnim.start()
            return true
        }
        case "turn_left":
        case "turn_right":
            if (!airborne) { statusText = "TAKE OFF FIRST"; return false }
            statusText = action === "turn_left" ? "TURNING LEFT" : "TURNING RIGHT"
            turnAnim.to = heading + (action === "turn_left" ? 45 : -45)
            turnAnim.start()
            return true
        case "flip_forward":
        case "flip_back":
        case "flip_left":
        case "flip_right": {
            if (!airborne) { statusText = "TAKE OFF FIRST"; return false }
            statusText = "FLIP " + action.substring(5).toUpperCase()
            var aroundX = action === "flip_forward" || action === "flip_back"
            var sign = (action === "flip_forward" || action === "flip_right") ? 1 : -1
            flipAnim.axisX = aroundX
            flipAnim.direction = sign
            flipAnim.start()
            return true
        }
        case "go_home":
            if (!airborne) { statusText = "TAKE OFF FIRST"; return false }
            statusText = "RETURNING HOME"
            homeAnim.start()
            return true
        default:
            return false
        }
    }

    function finished() {
        statusText = airborne ? (linked ? "FLYING" : "FLYING (PREVIEW)") : (linked ? "READY" : "LANDED")
        runNext()
    }

    function resetView() {
        orbitOrigin.eulerRotation = Qt.vector3d(-24, 38, 0)
        camera.position = Qt.vector3d(0, 0, 38)
    }

    // ---- animations -----------------------------------------------------
    NumberAnimation {
        id: verticalAnim
        target: rig; property: "y"
        duration: 900; easing.type: Easing.InOutCubic
        onFinished: sceneRoot.finished()
    }

    SequentialAnimation {
        id: landAnim
        NumberAnimation { target: rig; property: "y"; to: 0; duration: 1100; easing.type: Easing.InOutCubic }
        ScriptAction { script: { sceneRoot.airborne = false } }
        PauseAnimation { duration: 350 }
        onFinished: sceneRoot.finished()
    }

    ParallelAnimation {
        id: moveAnim
        property vector3d to
        property real pitch: 0
        property real roll: 0
        Vector3dAnimation { target: rig; property: "position"; to: moveAnim.to; duration: 950; easing.type: Easing.InOutQuad }
        SequentialAnimation {
            ParallelAnimation {
                NumberAnimation { target: attitude; property: "pitch"; to: moveAnim.pitch; duration: 260; easing.type: Easing.OutQuad }
                NumberAnimation { target: attitude; property: "roll";  to: moveAnim.roll;  duration: 260; easing.type: Easing.OutQuad }
            }
            PauseAnimation { duration: 380 }
            ParallelAnimation {
                NumberAnimation { target: attitude; property: "pitch"; to: 0; duration: 310; easing.type: Easing.InOutQuad }
                NumberAnimation { target: attitude; property: "roll";  to: 0; duration: 310; easing.type: Easing.InOutQuad }
            }
        }
        onFinished: sceneRoot.finished()
    }

    NumberAnimation {
        id: turnAnim
        target: sceneRoot; property: "heading"
        duration: 700; easing.type: Easing.InOutCubic
        onFinished: sceneRoot.finished()
    }

    ParallelAnimation {
        id: flipAnim
        property bool axisX: true
        property int direction: 1
        NumberAnimation {
            target: attitude; property: flipAnim.axisX ? "flipX" : "flipZ"
            from: 0; to: 360 * flipAnim.direction; duration: 720; easing.type: Easing.InOutSine
        }
        SequentialAnimation {
            NumberAnimation { target: rig; property: "y"; to: rig.position.y + 18; duration: 300; easing.type: Easing.OutQuad }
            NumberAnimation { target: rig; property: "y"; to: rig.position.y;      duration: 420; easing.type: Easing.InQuad }
        }
        onFinished: { attitude.flipX = 0; attitude.flipZ = 0; sceneRoot.finished() }
    }

    ParallelAnimation {
        id: homeAnim
        Vector3dAnimation { target: rig; property: "position"; to: Qt.vector3d(0, sceneRoot.hoverHeight, 0); duration: 1400; easing.type: Easing.InOutCubic }
        NumberAnimation { target: sceneRoot; property: "heading"; to: 0; duration: 1000; easing.type: Easing.InOutCubic }
        onFinished: sceneRoot.finished()
    }

    // ---- ground texture (drawn once, tiled over the floor) ---------------
    Item {
        id: gridSource
        width: 256; height: 256
        visible: false
        Canvas {
            anchors.fill: parent
            onPaint: {
                var ctx = getContext("2d")
                ctx.fillStyle = "#1c2230"
                ctx.fillRect(0, 0, width, height)
                ctx.strokeStyle = "#273045"
                ctx.lineWidth = 1
                for (var i = 0; i <= 4; i++) {
                    var p = i * 64 + 0.5
                    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, height); ctx.stroke()
                    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(width, p); ctx.stroke()
                }
                ctx.strokeStyle = "#3b4a68"
                ctx.lineWidth = 2
                ctx.strokeRect(1, 1, width - 2, height - 2)
            }
        }
    }

    // ---- the 3D view ----------------------------------------------------
    View3D {
        id: view
        anchors.fill: parent
        anchors.margins: 1

        environment: SceneEnvironment {
            clearColor: "#141a26"
            backgroundMode: SceneEnvironment.Color
            antialiasingMode: SceneEnvironment.MSAA
            antialiasingQuality: SceneEnvironment.High
            tonemapMode: SceneEnvironment.TonemapModeAces
            aoStrength: 25
            aoDistance: 5
            aoSoftness: 50
        }

        // camera orbits around a pivot that glides after the drone
        Node {
            id: orbitOrigin
            position: sceneRoot.followDrone ? Qt.vector3d(rig.position.x, rig.position.y + 3, rig.position.z)
                                            : sceneRoot.anchorPos
            eulerRotation: Qt.vector3d(-24, 38, 0)
            Behavior on position { Vector3dAnimation { duration: 500; easing.type: Easing.OutQuad } }
            PerspectiveCamera {
                id: camera
                position: Qt.vector3d(0, 0, 38)
                clipNear: 1
                clipFar: 2000
                fieldOfView: 55
            }
        }

        DirectionalLight {
            eulerRotation.x: -55
            eulerRotation.y: 28
            brightness: 2.6
            color: "#fff4e4"
            castsShadow: true
            shadowFactor: 70
            shadowMapQuality: Light.ShadowMapQualityVeryHigh
            shadowBias: 8
        }
        DirectionalLight {
            eulerRotation.x: -25
            eulerRotation.y: -150
            brightness: 0.9
            color: "#cfd9ff"
        }
        DirectionalLight {
            eulerRotation.x: -88
            eulerRotation.y: 0
            brightness: 1.5
            color: "#e8eefc"
        }

        // floor
        Model {
            source: "#Rectangle"
            eulerRotation.x: -90
            scale: Qt.vector3d(6, 6, 1)        // 600 x 600 cm
            receivesShadows: true
            castsShadows: false
            materials: PrincipledMaterial {
                baseColorMap: Texture {
                    sourceItem: gridSource
                    scaleU: 30; scaleV: 30         // 20 cm tiles, 5 cm cells
                    tilingModeHorizontal: Texture.Repeat
                    tilingModeVertical: Texture.Repeat
                    generateMipmaps: true
                    mipFilter: Texture.Linear
                }
                roughness: 0.92
                metalness: 0
            }
        }

        // take-off pad
        Model {
            source: "#Cylinder"
            position: Qt.vector3d(0, 0.15, 0)
            scale: Qt.vector3d(0.34, 0.003, 0.34)
            receivesShadows: true
            castsShadows: false
            materials: PrincipledMaterial { baseColor: "#3c5a3f"; roughness: 0.95 }
        }
        Model {
            source: "#Cylinder"
            position: Qt.vector3d(0, 0.3, 0)
            scale: Qt.vector3d(0.22, 0.003, 0.22)
            castsShadows: false
            materials: PrincipledMaterial { baseColor: "#223a2a"; roughness: 0.95 }
        }

        // soft contact shadow that fades as the drone climbs
        Model {
            source: "#Cylinder"
            position: Qt.vector3d(rig.position.x, 0.5, rig.position.z)
            scale: Qt.vector3d(0.17 + rig.position.y * 0.0009, 0.002, 0.17 + rig.position.y * 0.0009)
            opacity: Math.max(0, 0.55 - rig.position.y * 0.002)
            castsShadows: false
            materials: PrincipledMaterial { baseColor: "#000000"; roughness: 1; lighting: PrincipledMaterial.NoLighting }
        }

        // drone rig: position + heading, then attitude (pitch/roll/flips), then the model
        Node {
            id: rig
            position: Qt.vector3d(0, 0, 0)
            eulerRotation.y: sceneRoot.heading

            Node {
                id: attitude
                property real pitch: 0
                property real roll: 0
                property real flipX: 0
                property real flipZ: 0
                // lift the model so the feet rest on the pad
                position: Qt.vector3d(0, 1.6, 0)
                eulerRotation: Qt.vector3d(pitch + flipX, 0, roll + flipZ)

                Drone {
                    id: drone
                    ledColor: sceneRoot.linked ? "#2b8cff" : "#ff5a3c"
                    NumberAnimation on propAngle {
                        from: 0; to: 360
                        duration: 130
                        loops: Animation.Infinite
                        running: sceneRoot.airborne
                    }
                }
            }
        }

        OrbitCameraController {
            anchors.fill: parent
            origin: orbitOrigin
            camera: camera
            panEnabled: false
            xSpeed: 0.3; ySpeed: 0.3
        }
    }

    // ---- overlay --------------------------------------------------------
    Rectangle {
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.margins: 10
        width: hudColumn.width + 20
        height: hudColumn.height + 14
        radius: 6
        color: "#a0101520"
        border.color: "#3a4a62"
        Column {
            id: hudColumn
            anchors.centerIn: parent
            spacing: 2
            Text { text: "3D PREVIEW"; color: "#9fb3d1"; font.pixelSize: 11; font.bold: true; font.letterSpacing: 1.2 }
            Text {
                text: sceneRoot.statusText
                color: sceneRoot.airborne ? "#6ee7a0" : "#e0e6f0"
                font.pixelSize: 13; font.bold: true
            }
            Text {
                text: "ALT " + Math.round(sceneRoot.altitude) + " cm   HDG " + ((Math.round(-sceneRoot.heading) % 360 + 360) % 360) + "°"
                color: "#cfd8e6"; font.pixelSize: 11; font.family: "Consolas"
            }
            Text {
                text: "X " + Math.round(rig.position.x) + "  Z " + Math.round(-rig.position.z) + "   " + (sceneRoot.linked ? "LINK OK" : "NOT LINKED")
                color: sceneRoot.linked ? "#8ec5ff" : "#ffb199"; font.pixelSize: 11; font.family: "Consolas"
            }
        }
    }

    Rectangle {
        anchors.top: parent.top
        anchors.right: parent.right
        anchors.margins: 10
        width: resetLabel.width + 20
        height: 26
        radius: 6
        color: resetArea.containsMouse ? "#3a4a62" : "#a0242c4d"
        border.color: "#3a4a62"
        Text { id: resetLabel; anchors.centerIn: parent; text: "Reset view"; color: "white"; font.pixelSize: 11; font.bold: true }
        MouseArea { id: resetArea; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: sceneRoot.resetView() }
    }

    Text {
        anchors.bottom: parent.bottom
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.margins: 8
        text: "drag to orbit · wheel to zoom"
        color: "#6c7a93"
        font.pixelSize: 10
    }
}
