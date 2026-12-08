// Theme toggle, mobile drawer, in-page TOC scrollspy, reference filter & BibTeX copy
(function () {
  const saved = localStorage.getItem("zva-theme");
  if (saved) document.documentElement.setAttribute("data-theme", saved);

  const toggleBtn = document.getElementById("theme-toggle");
  if (toggleBtn) {
    const syncLabel = () => {
      const dark = document.documentElement.getAttribute("data-theme") === "dark";
      toggleBtn.textContent = dark ? "Light mode" : "Dark mode";
    };
    syncLabel();
    toggleBtn.addEventListener("click", () => {
      const dark = document.documentElement.getAttribute("data-theme") === "dark";
      const next = dark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("zva-theme", next);
      syncLabel();
    });
  }

  const menuBtn = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
  }

  // Sidebar live search (filters nav links & ref cards if present)
  const search = document.getElementById("site-search");
  if (search) {
    search.addEventListener("input", () => {
      const q = search.value.trim().toLowerCase();
      document.querySelectorAll(".ref-card").forEach((card) => {
        const text = card.textContent.toLowerCase();
        card.style.display = !q || text.includes(q) ? "" : "none";
      });
      document.querySelectorAll("tbody tr").forEach((tr) => {
        if (!document.body.dataset.filterTables) return;
        const text = tr.textContent.toLowerCase();
        tr.style.display = !q || text.includes(q) ? "" : "none";
      });
    });
  }

  // Category filter pills on references.html
  document.querySelectorAll(".filter-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".filter-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      const cat = pill.dataset.cat;
      document.querySelectorAll(".ref-card").forEach((card) => {
        card.style.display = cat === "ALL" || card.dataset.cat === cat ? "" : "none";
      });
    });
  });

  // Copy BibTeX button
  document.querySelectorAll(".copy-bib-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.target);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent);
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = orig), 1400);
      } catch (e) {
        btn.textContent = "Select & Copy";
      }
    });
  });

  // Right TOC scrollspy
  const tocLinks = Array.from(document.querySelectorAll(".toc a"));
  const headings = tocLinks
    .map((a) => document.getElementById(a.getAttribute("href").slice(1)))
    .filter(Boolean);
  if (headings.length && "IntersectionObserver" in window) {
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            tocLinks.forEach((a) => a.classList.remove("active"));
            const act = document.querySelector(`.toc a[href="#${entry.target.id}"]`);
            if (act) act.classList.add("active");
          }
        });
      },
      { rootMargin: "-15% 0px -70% 0px" }
    );
    headings.forEach((h) => obs.observe(h));
  }
})();
