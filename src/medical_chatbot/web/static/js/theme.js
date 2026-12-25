// Loaded synchronously in <head> to avoid a flash of the wrong theme
(() => {
  const root = document.documentElement;
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)");

  try {
    const saved = localStorage.getItem("theme");
    if (saved === "light" || saved === "dark") root.dataset.theme = saved;
  } catch {
    // Storage can be blocked; the system theme still applies
  }

  document.addEventListener("click", (event) => {
    if (!event.target.closest("#theme-toggle")) return;
    const current = root.dataset.theme || (prefersDark.matches ? "dark" : "light");
    root.dataset.theme = current === "dark" ? "light" : "dark";
    try {
      localStorage.setItem("theme", root.dataset.theme);
    } catch {
      // Not remembered across reloads
    }
  });
})();
