/* =========================================================
   TRAFFISENSE DASHBOARD JAVASCRIPT
   ========================================================= */


/* =========================================================
   LOAD AI SYSTEM STATUS
   ========================================================= */

async function loadSystemStatus() {
    try {
        const response = await fetch("/api/status");

        if (!response.ok) {
            throw new Error("Unable to fetch system status.");
        }

        const data = await response.json();

        const vehiclesDetected = document.getElementById("vehiclesDetected");

        if (vehiclesDetected) {
            vehiclesDetected.textContent = data.vehicles_detected;
        }


        const trackedVehicles = document.getElementById("trackedVehicles");

        if (trackedVehicles) {
            trackedVehicles.textContent = data.tracked_vehicles;
        }


        const emergencyStatus =
            document.getElementById("emergencyStatus");

        const emergencyPanelStatus =
            document.getElementById("emergencyPanelStatus");


        if (data.emergency_detected === true) {

            if (emergencyStatus) {
                emergencyStatus.textContent = "Emergency Detected";
            }

            if (emergencyPanelStatus) {
                emergencyPanelStatus.textContent =
                    "Emergency Vehicle Detected";
            }

        } else {

            if (emergencyStatus) {
                emergencyStatus.textContent = "No Emergency";
            }

            if (emergencyPanelStatus) {
                emergencyPanelStatus.textContent =
                    "No Emergency Detected";
            }
        }


        const processingStatus =
            document.getElementById("processingStatus");

        if (processingStatus) {
            processingStatus.textContent = "Active";
        }


        console.log("TraffiSense AI Results:", data);

    } catch (error) {

        console.error(
            "Error loading TraffiSense status:",
            error
        );
    }
}


/* =========================================================
   SIDEBAR NAVIGATION
   ========================================================= */

function setupNavigation() {

    const navigationItems =
        document.querySelectorAll(".navigation .nav-item");


    navigationItems.forEach(function (item) {

        item.addEventListener("click", function (event) {

            event.preventDefault();


            /* Remove active state from all buttons */

            navigationItems.forEach(function (navItem) {

                navItem.classList.remove("active");

            });


            /* Add active state to clicked button */

            item.classList.add("active");


            const itemText =
                item.querySelector("span:last-child").textContent.trim();


            /* =========================================
               DASHBOARD
               ========================================= */

            if (itemText === "Dashboard") {

                window.scrollTo({
                    top: 0,
                    behavior: "smooth"
                });

            }


            /* =========================================
               VIDEO ANALYSIS
               ========================================= */

            else if (itemText === "Video Analysis") {

                const section =
                    document.getElementById("videoSection");

                if (section) {

                    section.scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });

                }

            }


            /* =========================================
               TRAFFIC ANALYTICS
               ========================================= */

            else if (itemText === "Traffic Analytics") {

                const section =
                    document.getElementById("analyticsSection");

                if (section) {

                    section.scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });

                }

            }


            /* =========================================
               EMERGENCY MONITORING
               ========================================= */

            else if (itemText === "Emergency Monitoring") {

                const section =
                    document.getElementById("emergencySection");

                if (section) {

                    section.scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });

                }

            }


            /* =========================================
               SETTINGS
               ========================================= */

            else if (itemText === "Settings") {

                const section =
                    document.getElementById("settingsSection");

                if (section) {

                    section.scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });

                }

            }

        });

    });
}


/* =========================================================
   VIDEO MONITORING
   ========================================================= */

function monitorVideo() {

    const video =
        document.getElementById("trafficVideo");


    if (!video) {
        return;
    }


    video.addEventListener("play", function () {

        console.log("Traffic video started.");

    });


    video.addEventListener("pause", function () {

        console.log("Traffic video paused.");

    });


    video.addEventListener("ended", function () {

        console.log("Traffic video completed.");

    });


    video.addEventListener("error", function () {

        console.error(
            "Unable to load traffic video."
        );

    });

}


/* =========================================================
   PAGE INITIALIZATION
   ========================================================= */

document.addEventListener(
    "DOMContentLoaded",
    function () {

        loadSystemStatus();

        setupNavigation();

        monitorVideo();

    }
);