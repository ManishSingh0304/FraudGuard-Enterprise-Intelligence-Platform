(() => {
  const toastContainer = document.getElementById("toast-container");

  function showToast(message, variant = "success") {
    if (!toastContainer) return;
    const toast = document.createElement("div");
    const colorClass =
      variant === "error"
        ? "border-rose-500/40 bg-rose-950/90 text-rose-200"
        : "border-emerald-500/40 bg-emerald-950/90 text-emerald-200";
    toast.className = `toast-enter pointer-events-auto rounded-xl border px-4 py-2.5 text-xs font-medium shadow-xl backdrop-blur ${colorClass}`;
    toast.textContent = message;
    toastContainer.appendChild(toast);
    setTimeout(() => toast.remove(), 3500);
  }

  async function apiRequest(url, options = {}) {
    const response = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      credentials: "same-origin",
      ...options,
    });
    if (response.status === 204) return null;
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "Request failed.";
      throw new Error(detail);
    }
    return data;
  }

  function formToJson(form) {
    const raw = Object.fromEntries(new FormData(form).entries());
    if (raw.project_id) raw.project_id = Number(raw.project_id);
    if (raw.due_date === "") raw.due_date = null;
    return raw;
  }

  // Auth: Login
  const loginForm = document.getElementById("login-form");
  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const errorBox = document.getElementById("auth-error");
      errorBox.classList.add("hidden");
      try {
        await apiRequest("/api/v1/auth/login", {
          method: "POST",
          body: JSON.stringify(formToJson(loginForm)),
        });
        window.location.href = "/";
      } catch (err) {
        errorBox.textContent = err.message;
        errorBox.classList.remove("hidden");
      }
    });
  }

  // Auth: Demo autofill
  const fillDemoBtn = document.getElementById("fill-demo-btn");
  if (fillDemoBtn) {
    fillDemoBtn.addEventListener("click", () => {
      document.getElementById("email").value = fillDemoBtn.dataset.email || "";
      document.getElementById("password").value = fillDemoBtn.dataset.password || "";
    });
  }

  // Auth: Register
  const registerForm = document.getElementById("register-form");
  if (registerForm) {
    registerForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const errorBox = document.getElementById("auth-error");
      errorBox.classList.add("hidden");
      try {
        await apiRequest("/api/v1/auth/register", {
          method: "POST",
          body: JSON.stringify(formToJson(registerForm)),
        });
        window.location.href = "/";
      } catch (err) {
        errorBox.textContent = err.message;
        errorBox.classList.remove("hidden");
      }
    });
  }

  // Auth: Logout
  const logoutBtn = document.getElementById("logout-btn");
  if (logoutBtn) {
    logoutBtn.addEventListener("click", async () => {
      await apiRequest("/api/v1/auth/logout", { method: "POST" });
      window.location.href = "/login";
    });
  }

  // Modals
  const bindModal = (openBtnId, modalId) => {
    const openBtn = document.getElementById(openBtnId);
    const modal = document.getElementById(modalId);
    if (openBtn && modal) {
      openBtn.addEventListener("click", () => modal.classList.remove("hidden"));
    }
  };
  bindModal("open-project-modal-btn", "project-modal");
  bindModal("open-task-modal-btn", "task-modal");

  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.closeModal);
      if (target) target.classList.add("hidden");
    });
  });

  // Create Project
  const createProjectForm = document.getElementById("create-project-form");
  if (createProjectForm) {
    createProjectForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await apiRequest("/api/v1/projects", {
          method: "POST",
          body: JSON.stringify(formToJson(createProjectForm)),
        });
        showToast("Project created");
        window.location.reload();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  }

  // Create Task
  const createTaskForm = document.getElementById("create-task-form");
  if (createTaskForm) {
    createTaskForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await apiRequest("/api/v1/tasks", {
          method: "POST",
          body: JSON.stringify(formToJson(createTaskForm)),
        });
        showToast("Task created");
        window.location.reload();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  }

  // Delete Project
  document.querySelectorAll("[data-delete-project]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await apiRequest(`/api/v1/projects/${btn.dataset.deleteProject}`, { method: "DELETE" });
        showToast("Project deleted");
        window.location.reload();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  });

  // Delete Task
  document.querySelectorAll("[data-delete-task]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await apiRequest(`/api/v1/tasks/${btn.dataset.deleteTask}`, { method: "DELETE" });
        showToast("Task deleted");
        window.location.reload();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  });

  // Update Task Status
  document.querySelectorAll("[data-task-status]").forEach((select) => {
    select.addEventListener("change", async () => {
      try {
        await apiRequest(`/api/v1/tasks/${select.dataset.taskStatus}`, {
          method: "PATCH",
          body: JSON.stringify({ status: select.value }),
        });
        showToast("Task status updated");
        window.location.reload();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  });

  // Client-side quick filter on dashboard task table
  const searchInput = document.getElementById("task-search");
  const statusFilter = document.getElementById("task-status-filter");
  const filterRows = () => {
    const query = (searchInput?.value || "").trim().toLowerCase();
    const status = statusFilter?.value || "";
    document.querySelectorAll(".task-row").forEach((row) => {
      const title = row.dataset.title || "";
      const rowStatus = row.dataset.status || "";
      const matchesQuery = !query || title.includes(query);
      const matchesStatus = !status || rowStatus === status;
      row.classList.toggle("hidden", !(matchesQuery && matchesStatus));
    });
  };
  searchInput?.addEventListener("input", filterRows);
  statusFilter?.addEventListener("change", filterRows);
})();
