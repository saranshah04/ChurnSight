
document.addEventListener("DOMContentLoaded", function () {
    const menuToggle = document.getElementById("menuToggle");
    const sideMenu = document.getElementById("sideMenu");

    if (!menuToggle || !sideMenu) {
        return;
    }

    function openMenu() {
        sideMenu.classList.add("menu-open");
        menuToggle.classList.add("toggle-active");
        menuToggle.setAttribute("aria-expanded", "true");
        menuToggle.setAttribute("aria-label", "Close navigation menu");
        sideMenu.setAttribute("aria-hidden", "false");
    }

    function closeMenu() {
        sideMenu.classList.remove("menu-open");
        menuToggle.classList.remove("toggle-active");
        menuToggle.setAttribute("aria-expanded", "false");
        menuToggle.setAttribute("aria-label", "Open navigation menu");
        sideMenu.setAttribute("aria-hidden", "true");
    }

    menuToggle.addEventListener("click", function (event) {
        event.stopPropagation();

        if (sideMenu.classList.contains("menu-open")) {
            closeMenu();
        } else {
            openMenu();
        }
    });

    sideMenu.addEventListener("click", function (event) {
        event.stopPropagation();

        if (event.target.closest("a")) {
            closeMenu();
        }
    });

    document.addEventListener("click", function (event) {
        if (
            !sideMenu.contains(event.target) &&
            !menuToggle.contains(event.target)
        ) {
            closeMenu();
        }
    });

    document.addEventListener("keydown", function (event) {
        if (event.key === "Escape") {
            closeMenu();
        }
    });
});
