from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from tkinter import filedialog, messagebox, ttk

from experiment_workbench import __version__
from experiment_workbench.core.engine_manager import EngineManager
from experiment_workbench.core.event_log import EventLog
from experiment_workbench.core.gguf_inspector import GGUFInspection, inspect_gguf_file
from experiment_workbench.core.model_inspector import ModelInspection, inspect_model_directory
from experiment_workbench.core.paths import app_data_dir, resource_path
from experiment_workbench.core.process import hidden_process_options
from experiment_workbench.core.settings import SettingsStore
from experiment_workbench.core.system_probe import collect_system_info


BG = "#17131d"
PANEL = "#241d2b"
PANEL_ALT = "#2d2435"
PANEL_SOFT = "#35283a"
TEXT = "#f6edf3"
MUTED = "#b8a8b7"
ROSE = "#e6a1c0"
ROSE_DARK = "#b96f94"
MINT = "#9fd4c2"
GOLD = "#e7c58a"
RED = "#e58f98"

SCENARIO_SET_OPTIONS = {
    "balanced_v2": "Расширенный набор v2 · 192 сценария (8 контекстов)",
    "factorial_v2": "Факторный набор v2 · 144 сценария (6 групп)",
    "pilot_v1": "Быстрый пилот v1 · 16 сценариев",
}
SCENARIO_SET_FILES = {
    "balanced_v2": "scenarios/benchmark_v2.json",
    "factorial_v2": "scenarios/factorial_v2.json",
    "pilot_v1": "scenarios/pilot_v1.json",
}


class ExperimentWorkbench(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Experiment Workbench — Velvet Lab")
        self.geometry("1180x780")
        self.minsize(1000, 680)
        self.configure(bg=BG)
        self.option_add("*Font", ("Segoe UI", 10))

        self.settings_store = SettingsStore()
        self.settings = self.settings_store.load()
        self.events = EventLog()
        self.engine = EngineManager()
        self.model_path = tk.StringVar(value=self.settings.get("model_path", ""))
        self.gguf_path = tk.StringVar(value=self.settings.get("gguf_path", ""))
        selected_scenario_set = self.settings.get("scenario_set", "balanced_v2")
        if selected_scenario_set not in SCENARIO_SET_OPTIONS:
            selected_scenario_set = "balanced_v2"
        self.scenario_set_var = tk.StringVar(value=selected_scenario_set)
        self.status_var = tk.StringVar(value="Лаборатория готова к работе")
        self.operation_var = tk.StringVar(value="Готово к работе")
        self.operation_detail_var = tk.StringVar(value="Ожидание")
        self.engine_detail_var = tk.StringVar(value="Статус движка ещё не проверен.")
        self.is_busy = False
        self.operation_started_at: float | None = None
        self.operation_progress_started_at: float | None = None
        self.operation_progress_current: int | None = None
        self.operation_progress_total: int | None = None
        self.operation_after_id: str | None = None
        self.analysis_run_paths: list[Path] = []
        self.analysis_output_dir: Path | None = None
        self.experiment_states = {
            "MOT-EXP0": ("Ожидает запуска", MUTED),
            "MOT-EXP1": ("Ожидает запуска", MUTED),
            "DYN-4A": ("Ожидает запуска", MUTED),
        }
        self.log_lines: list[str] = []
        self.last_inspection: ModelInspection | None = None
        self.last_gguf_inspection: GGUFInspection | None = None
        self.last_gguf_report_text: str | None = None
        self.page = "overview"
        self._setup_style()
        self._build_shell()
        self.show_page("overview")
        self.events.write("application_started", {"version": __version__})
        self.refresh_status()

    def _setup_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Velvet.Horizontal.TProgressbar",
            troughcolor=PANEL_ALT,
            background=ROSE,
            bordercolor=PANEL_ALT,
            lightcolor=ROSE,
            darkcolor=ROSE_DARK,
        )

    def _build_shell(self) -> None:
        shell = tk.Frame(self, bg=BG)
        shell.pack(fill="both", expand=True)

        sidebar = tk.Frame(shell, bg="#201927", width=224)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = tk.Frame(sidebar, bg="#201927")
        brand.pack(fill="x", padx=20, pady=(24, 26))
        tk.Label(
            brand, text="♡", bg="#201927", fg=ROSE, font=("Segoe UI", 25, "bold")
        ).pack(anchor="w")
        tk.Label(
            brand, text="VELVET LAB", bg="#201927", fg=TEXT,
            font=("Segoe UI Semibold", 15),
        ).pack(anchor="w")
        tk.Label(
            brand, text="curiosity looks good on you", bg="#201927",
            fg=MUTED, font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(3, 0))

        self.nav_buttons: dict[str, tk.Button] = {}
        nav_items = [
            ("overview", "⌂", "Обзор"),
            ("model", "◈", "Модель"),
            ("experiments", "✧", "Эксперименты"),
            ("analysis", "⌁", "Анализ"),
            ("results", "▤", "Результаты"),
            ("journal", "☷", "Журнал"),
        ]
        for key, symbol, label in nav_items:
            button = tk.Button(
                sidebar,
                text=f"  {symbol}    {label}",
                anchor="w",
                command=lambda selected=key: self.show_page(selected),
                bg="#201927",
                fg=MUTED,
                activebackground=PANEL_SOFT,
                activeforeground=TEXT,
                relief="flat",
                bd=0,
                padx=16,
                pady=12,
                font=("Segoe UI", 10),
                cursor="hand2",
            )
            button.pack(fill="x", padx=12, pady=2)
            self.nav_buttons[key] = button

        footer = tk.Frame(sidebar, bg="#201927")
        footer.pack(side="bottom", fill="x", padx=20, pady=20)
        tk.Label(
            footer, text="LOCAL RESEARCH ONLY", bg="#201927",
            fg="#8f7e91", font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            footer, text=f"Version {__version__}", bg="#201927",
            fg="#8f7e91", font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(4, 0))

        main = tk.Frame(shell, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        header = tk.Frame(main, bg=BG)
        header.pack(fill="x", padx=30, pady=(24, 14))
        self.page_title = tk.Label(
            header, text="Обзор", bg=BG, fg=TEXT,
            font=("Segoe UI Semibold", 22),
        )
        self.page_title.pack(anchor="w")
        self.page_subtitle = tk.Label(
            header, text="Тихое место для больших вопросов.", bg=BG,
            fg=MUTED, font=("Segoe UI", 10),
        )
        self.page_subtitle.pack(anchor="w", pady=(4, 0))

        operation_bar = tk.Frame(
            main, bg=PANEL_ALT, highlightthickness=1, highlightbackground="#49364c"
        )
        operation_bar.pack(fill="x", padx=30, pady=(0, 10))
        self.operation_status_label = tk.Label(
            operation_bar, textvariable=self.operation_var, bg=PANEL_ALT,
            fg=MINT, font=("Segoe UI Semibold", 9), anchor="w",
        )
        self.operation_status_label.pack(side="left", padx=14, pady=9)
        self.operation_progress = ttk.Progressbar(
            operation_bar, mode="indeterminate", length=190,
            style="Velvet.Horizontal.TProgressbar",
        )
        self.operation_progress.pack(side="right", padx=(8, 14), pady=8)
        self.operation_progress.stop()
        self.operation_detail_label = tk.Label(
            operation_bar, textvariable=self.operation_detail_var,
            bg=PANEL_ALT, fg=MUTED, font=("Segoe UI", 8), anchor="e",
        )
        self.operation_detail_label.pack(side="right", padx=8, pady=9)

        self.body = tk.Frame(main, bg=BG)
        self.body.pack(fill="both", expand=True, padx=30, pady=(4, 14))

        statusbar = tk.Frame(main, bg="#211a28", height=38)
        statusbar.pack(fill="x", side="bottom")
        statusbar.pack_propagate(False)
        tk.Label(
            statusbar, textvariable=self.status_var, bg="#211a28",
            fg=MUTED, font=("Segoe UI", 9),
        ).pack(side="left", padx=18, pady=8)
        self.engine_badge = tk.Label(
            statusbar, text="ML Engine: не подготовлен", bg="#211a28",
            fg=GOLD, font=("Segoe UI", 9, "bold"),
        )
        self.engine_badge.pack(side="right", padx=18)

    def _card(self, parent: tk.Widget, title: str, subtitle: str | None = None) -> tk.Frame:
        card = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground="#3b2e40")
        tk.Label(
            card, text=title, bg=PANEL, fg=TEXT,
            font=("Segoe UI Semibold", 12),
        ).pack(anchor="w", padx=18, pady=(15, 2))
        if subtitle:
            tk.Label(
                card, text=subtitle, bg=PANEL, fg=MUTED,
                font=("Segoe UI", 9), wraplength=560, justify="left",
            ).pack(anchor="w", padx=18, pady=(0, 10))
        return card

    def _button(
        self, parent: tk.Widget, label: str, command: Callable[[], None],
        primary: bool = False, compact: bool = False,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=label,
            command=command,
            bg=ROSE_DARK if primary else PANEL_SOFT,
            fg="#1c1420" if primary else TEXT,
            activebackground=ROSE if primary else "#49364c",
            activeforeground="#1c1420" if primary else TEXT,
            relief="flat",
            bd=0,
            padx=14 if compact else 18,
            pady=8 if compact else 10,
            font=("Segoe UI Semibold", 9 if compact else 10),
            cursor="hand2",
        )

    def show_page(self, page: str) -> None:
        self.page = page
        for child in self.body.winfo_children():
            child.destroy()
        for key, button in self.nav_buttons.items():
            button.configure(
                bg=PANEL_SOFT if key == page else "#201927",
                fg=TEXT if key == page else MUTED,
            )

        titles = {
            "overview": ("Обзор", "Тихое место для больших вопросов."),
            "model": ("Модель", "Выбираем модель. Не трогаем её исходные файлы."),
            "experiments": ("Эксперименты", "От первого прохода до причинных вмешательств."),
            "analysis": ("Анализ активаций", "Изучаем сохранённые hidden states — без повторной загрузки модели."),
            "results": ("Результаты", "Каждый запуск сохраняется отдельно и воспроизводимо."),
            "journal": ("Журнал", "Технические события без лишнего содержимого."),
        }
        title, subtitle = titles[page]
        self.page_title.configure(text=title)
        self.page_subtitle.configure(text=subtitle)
        getattr(self, f"_page_{page}")()

    def _page_overview(self) -> None:
        top = tk.Frame(self.body, bg=BG)
        top.pack(fill="x")
        welcome = self._card(
            top,
            "Добро пожаловать в Velvet Lab  ♡",
            "Здесь мы будем искать не красивые слова о чувствах, а проверяемые "
            "вычислительные сигналы внутри языковых моделей.",
        )
        welcome.pack(fill="x", pady=(0, 14))
        tk.Label(
            welcome, text="Начнём спокойно: проверим оборудование, выберем модель "
            "и подготовим исследовательский движок.",
            bg=PANEL, fg=ROSE, font=("Segoe UI", 10, "italic"),
        ).pack(anchor="w", padx=18, pady=(0, 16))

        columns = tk.Frame(self.body, bg=BG)
        columns.pack(fill="both", expand=True)
        columns.columnconfigure(0, weight=1)
        columns.columnconfigure(1, weight=1)

        system_card = self._card(columns, "Состояние системы")
        system_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=4)
        system = collect_system_info()
        gpu = system.gpus[0] if system.gpus else None
        gpu_text = (
            f"{gpu.name} · {gpu.memory_total_mb} MB VRAM"
            if gpu and gpu.memory_total_mb
            else (gpu.name if gpu else "NVIDIA GPU не обнаружена через nvidia-smi")
        )
        ram_text = (
            f"{system.ram_available_gb} / {system.ram_total_gb} GB доступно"
            if system.ram_total_gb is not None
            else "Сведения о RAM недоступны"
        )
        self._info_line(system_card, "Видеокарта", gpu_text)
        self._info_line(system_card, "Оперативная память", ram_text)
        self._info_line(system_card, "Операционная система", system.operating_system)
        for note in system.notes:
            tk.Label(system_card, text=note, bg=PANEL, fg=GOLD, wraplength=440,
                     justify="left", font=("Segoe UI", 8)).pack(anchor="w", padx=18, pady=(4, 10))

        model_card = self._card(columns, "Текущая модель")
        model_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=4)
        entry = tk.Entry(
            model_card, textvariable=self.model_path, bg="#17131d", fg=TEXT,
            insertbackground=TEXT, relief="flat", font=("Segoe UI", 9),
        )
        entry.pack(fill="x", padx=18, pady=(10, 8), ipady=9)
        actions = tk.Frame(model_card, bg=PANEL)
        actions.pack(fill="x", padx=18, pady=(0, 14))
        self._button(actions, "Выбрать папку", self.choose_model, compact=True).pack(side="left")
        self._button(actions, "Проверить", self.inspect_model, primary=True, compact=True).pack(
            side="left", padx=(8, 0)
        )
        self.model_status = tk.Label(
            model_card, text="Модель пока не выбрана.", bg=PANEL, fg=MUTED,
            justify="left", wraplength=440, font=("Segoe UI", 9),
        )
        self.model_status.pack(anchor="w", padx=18, pady=(0, 16))

        engine_card = self._card(
            self.body,
            "Исследовательский движок",
            "Изолированный Python 3.11 + PyTorch + Transformers. Установка запускается "
            "только по твоей кнопке и не меняет системный Python.",
        )
        engine_card.pack(fill="x", pady=(14, 0))
        engine_actions = tk.Frame(engine_card, bg=PANEL)
        engine_actions.pack(fill="x", padx=18, pady=(0, 16))
        self._button(
            engine_actions, "Подготовить ML Engine", self.install_engine, primary=True
        ).pack(side="left")
        self._button(
            engine_actions, "Проверить готовность", self.check_engine_readiness
        ).pack(side="left", padx=(8, 0))
        tk.Label(
            engine_card, textvariable=self.engine_detail_var, bg=PANEL,
            fg=MUTED, justify="left", wraplength=760, font=("Segoe UI", 9),
        ).pack(anchor="w", padx=18, pady=(0, 14))

        note = tk.Label(
            self.body,
            text="Модельные веса не входят в приложение. Их можно хранить где угодно "
            "и подключать через выбор папки.",
            bg=BG, fg=MUTED, font=("Segoe UI", 9),
        )
        note.pack(anchor="w", pady=(12, 0))

    def _page_model(self) -> None:
        card = self._card(
            self.body, "Паспорта локальных моделей",
            "Два независимых инспектора: каталог Hugging Face для экспериментов Workbench "
            "и отдельный GGUF-файл для определения профиля production-модели. "
            "Оба режима читают метаданные; веса не загружаются и не изменяются.",
        )
        card.pack(fill="x")

        tk.Label(
            card, text="Hugging Face Transformers — каталог модели",
            bg=PANEL, fg=TEXT, font=("Segoe UI Semibold", 9),
        ).pack(anchor="w", padx=18, pady=(12, 0))
        entry = tk.Entry(
            card, textvariable=self.model_path, bg="#17131d", fg=TEXT,
            insertbackground=TEXT, relief="flat",
        )
        entry.pack(fill="x", padx=18, pady=8, ipady=8)
        row = tk.Frame(card, bg=PANEL)
        row.pack(fill="x", padx=18, pady=(0, 12))
        self._button(row, "Выбрать папку…", self.choose_model).pack(side="left")
        self._button(row, "Проверить HF", self.inspect_model, primary=True).pack(
            side="left", padx=8
        )

        tk.Frame(card, bg=PANEL_ALT, height=1).pack(fill="x", padx=18, pady=2)

        tk.Label(
            card, text="GGUF — только паспорт файла, без загрузки модели",
            bg=PANEL, fg=TEXT, font=("Segoe UI Semibold", 9),
        ).pack(anchor="w", padx=18, pady=(10, 0))
        gguf_entry = tk.Entry(
            card, textvariable=self.gguf_path, bg="#17131d", fg=TEXT,
            insertbackground=TEXT, relief="flat",
        )
        gguf_entry.pack(fill="x", padx=18, pady=8, ipady=8)
        gguf_row = tk.Frame(card, bg=PANEL)
        gguf_row.pack(fill="x", padx=18, pady=(0, 14))
        self._button(gguf_row, "Выбрать GGUF…", self.choose_gguf).pack(side="left")
        self._button(
            gguf_row, "Прочитать метаданные GGUF", self.inspect_gguf, primary=True
        ).pack(side="left", padx=8)
        self._button(
            gguf_row, "SHA-256 (читает весь файл)", self.calculate_gguf_sha256
        ).pack(side="left", padx=8)
        gguf_copy_row = tk.Frame(card, bg=PANEL)
        gguf_copy_row.pack(fill="x", padx=18, pady=(0, 8))
        self._button(
            gguf_copy_row, "Копировать отчёт", self.copy_gguf_report, compact=True
        ).pack(side="left")

        self.model_details = tk.Text(
            self.body, height=18, bg=PANEL, fg=TEXT, insertbackground=TEXT,
            relief="flat", wrap="word", padx=14, pady=12, font=("Consolas", 9),
        )
        self.model_details.pack(fill="both", expand=True, pady=(14, 0))
        self.model_details.insert(
            "1.0",
            self.last_gguf_report_text
            if self.last_gguf_report_text is not None
            else (
                "Выбери каталог HF или отдельный GGUF-файл и нажми соответствующую кнопку.\n\n"
                "Быстрый просмотр читает заголовок, метаданные и описания тензоров, "
                "но не читает сами веса и не запускает inference. Полный SHA-256 можно "
                "посчитать отдельно по кнопке с подтверждением.\n\n"
                "Важно: паспорт GGUF не доказывает происхождение checkpoint или качество модели "
                "и пока не делает GGUF доступным для MOT-EXP1 в Workbench."
            ),
        )
        self.model_details.configure(state="disabled")

    def _page_experiments(self) -> None:
        # Keep the full experiment catalogue reachable on short screens.
        scrollbar = ttk.Scrollbar(self.body, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        canvas = tk.Canvas(
            self.body, bg=BG, highlightthickness=0, borderwidth=0,
            yscrollcommand=scrollbar.set,
        )
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.configure(command=canvas.yview)
        content = tk.Frame(canvas, bg=BG)
        content_window = canvas.create_window((0, 0), window=content, anchor="nw")

        def update_scroll_region(_event: object | None = None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def fit_content_width(event: tk.Event) -> None:
            canvas.itemconfigure(content_window, width=event.width)

        def scroll_with_mousewheel(event: tk.Event) -> str:
            button = getattr(event, "num", None)
            if button == 4:
                units = -3
            elif button == 5:
                units = 3
            else:
                delta = getattr(event, "delta", 0)
                units = -1 if delta > 0 else (1 if delta < 0 else 0)
            if units:
                canvas.yview_scroll(units, "units")
            return "break"

        def bind_mousewheel(widget: tk.Widget) -> None:
            widget.bind("<MouseWheel>", scroll_with_mousewheel, add="+")
            widget.bind("<Button-4>", scroll_with_mousewheel, add="+")
            widget.bind("<Button-5>", scroll_with_mousewheel, add="+")
            for child in widget.winfo_children():
                bind_mousewheel(child)

        content.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", fit_content_width)

        intro = self._card(
            content, "План экспериментов",
            "Каждая кнопка запускает отдельную проверку. Состояние и результат "
            "появятся здесь и в разделе «Результаты».",
        )
        intro.pack(fill="x", pady=(0, 12))

        scenario_card = self._card(
            content,
            "Набор сценариев для MOT-EXP1",
            "Расширенный набор проверяет перенос между восемью предметными областями. "
            "Старый факторный набор и быстрый пилот сохранены для сравнения.",
        )
        scenario_card.pack(fill="x", pady=(0, 12))
        scenario_row = tk.Frame(scenario_card, bg=PANEL)
        scenario_row.pack(fill="x", padx=18, pady=(8, 14))
        self.scenario_set_combo = ttk.Combobox(
            scenario_row,
            state="readonly",
            width=54,
            values=list(SCENARIO_SET_OPTIONS.values()),
        )
        self.scenario_set_combo.set(SCENARIO_SET_OPTIONS[self.scenario_set_var.get()])
        self.scenario_set_combo.pack(side="left")
        self.scenario_set_combo.bind(
            "<<ComboboxSelected>>", self._on_scenario_set_changed
        )
        tk.Label(
            scenario_row,
            text="Выбор сохраняется автоматически",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 8),
        ).pack(side="left", padx=12)

        steps = [
            (
                "DYN-4A", "Проверка воспроизводимости Temporal Memory Core",
                "Автоматически проверяет CUDA, запускает фиксированные seed 17, 29 и 43, "
                "перезагружает каждый checkpoint и формирует общую таблицу. Qwen не загружается.",
                "Запустить 3 seed на GPU", self.run_dyn4a_validation, True,
            ),
            (
                "DYN-4B-1", "Двунаправленный мост с языковой моделью",
                "Использует выбранную локальную Qwen3 как замороженный language probe: "
                "hidden states → Temporal Memory Core → обучаемый residual adapter → logits. "
                "Сначала проверяет свободную память, без загрузки весов.",
                "Проверить ресурсы и запустить pilot", self.run_dyn4b_bridge, True,
            ),
            (
                "MOT-EXP0", "Проверка модели",
                "Загружает токенизатор и Qwen3, затем выполняет контрольный forward pass.",
                "Проверить модель", self.run_model_check, True,
            ),
            (
                "MOT-EXP1", "Сбор активаций",
                "Собирает hidden states по выбранному набору и сохраняет полную информацию о сценариях.",
                "Запустить сбор активаций", self.run_pilot, True,
            ),
            (
                "MOT-EXP2", "Причинные тесты",
                "Activation Patching, Ablation и Steering.",
                "Будет добавлено позже", None, False,
            ),
            (
                "MOT-EXP3", "Мотивационная среда",
                "Состояния, действия и проверяемые последствия.",
                "Будет добавлено позже", None, False,
            ),
        ]
        self.experiment_status_labels: dict[str, tk.Label] = {}
        for code, title, description, button_text, action, available in steps:
            card = self._card(content, f"{code}  ·  {title}", description)
            card.pack(fill="x", pady=5)
            row = tk.Frame(card, bg=PANEL)
            row.pack(fill="x", padx=18, pady=(0, 14))
            button = self._button(
                row, button_text, action or (lambda: None),
                primary=available, compact=True,
            )
            if not available:
                button.configure(state="disabled")
            button.pack(side="left")
            state_text, state_color = self.experiment_states.get(
                code, ("Ожидает запуска", MUTED)
            )
            state_label = tk.Label(
                row, text=state_text, bg=PANEL, fg=state_color,
                font=("Segoe UI", 8),
            )
            state_label.pack(side="left", padx=12)
            self.experiment_status_labels[code] = state_label

        bind_mousewheel(content)
        canvas.yview_moveto(0)


    def _page_results(self) -> None:
        card = self._card(
            self.body, "История экспериментов",
            "Каждый запуск сохраняется локально. Выбери запись, чтобы посмотреть "
            "сводку, устройство и созданные файлы.",
        )
        card.pack(fill="both", expand=True)
        listbox = tk.Listbox(
            card, bg="#17131d", fg=TEXT, selectbackground=ROSE_DARK,
            selectforeground="#1c1420", relief="flat", height=9,
            font=("Consolas", 9),
        )
        listbox.pack(fill="x", padx=18, pady=(12, 8))
        runs_root = app_data_dir() / "runs"
        run_paths = sorted(
            (path for path in runs_root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
            reverse=True,
        ) if runs_root.exists() else []

        run_metadata: list[dict[str, object]] = []
        for path in run_paths:
            metadata_path = path / "run.json"
            try:
                data = json.loads(metadata_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    data = {}
            except (OSError, json.JSONDecodeError):
                data = {}
            run_metadata.append(data)
            summary = data.get("summary", {})
            summary = summary if isinstance(summary, dict) else {}
            experiment = str(data.get("experiment", "Запуск"))
            status = str(data.get("status", "неизвестно"))
            model_type = str(data.get("model_type") or "модель")
            detail = ""
            if summary.get("scenario_count") is not None:
                detail = f" · {summary.get('scenario_count')} сценариев"
            elif summary.get("forward_pass"):
                detail = " · forward pass"
            listbox.insert(
                "end",
                f"{experiment}  |  {status}  |  {model_type}{detail}  |  {path.name}",
            )

        if not run_paths:
            listbox.insert("end", "Пока нет запусков. Выполни MOT-EXP0 или MOT-EXP1.")

        details = tk.Text(
            card, height=10, bg="#1b1621", fg=TEXT, relief="flat",
            wrap="word", padx=14, pady=10, font=("Consolas", 9),
        )
        details.pack(fill="both", expand=True, padx=18, pady=(0, 10))

        def show_selected(_event: object | None = None) -> None:
            selection = listbox.curselection()
            if not selection or selection[0] >= len(run_paths):
                return
            index = selection[0]
            directory = run_paths[index]
            data = run_metadata[index]
            summary = data.get("summary", {})
            summary = summary if isinstance(summary, dict) else {}
            lines = [
                f"Эксперимент: {data.get('experiment', 'не указан')}",
                f"Статус: {data.get('status', 'неизвестно')}",
                f"Запуск: {directory.name}",
                f"Модель: {data.get('model_type') or 'не указана'}",
                f"Путь к модели: {data.get('model_path') or 'не указан'}",
                f"Код завершения: {data.get('exit_code', '—')}",
                "",
                "Сводка:",
            ]
            if summary:
                for key, value in summary.items():
                    lines.append(f"  {key}: {value}")
            else:
                lines.append("  Сводка пока отсутствует.")
            lines.extend(["", "Файлы:"])
            for name in sorted(item.name for item in directory.iterdir() if item.is_file()):
                lines.append(f"  {name}")
            if data.get("error"):
                lines.extend(["", f"Ошибка: {data['error']}"])
            details.configure(state="normal")
            details.delete("1.0", "end")
            details.insert("1.0", "\n".join(lines))
            details.configure(state="disabled")

        listbox.bind("<<ListboxSelect>>", show_selected)
        if run_paths:
            listbox.selection_set(0)
            show_selected()

        def open_selected() -> None:
            selection = listbox.curselection()
            if not selection or selection[0] >= len(run_paths):
                return
            directory = run_paths[selection[0]]
            if os.name == "nt":
                os.startfile(str(directory))  # type: ignore[attr-defined]
            else:
                messagebox.showinfo("Каталог результатов", str(directory))

        self._button(card, "Открыть папку выбранного запуска", open_selected).pack(
            anchor="w", padx=18, pady=(0, 16)
        )

    def _page_analysis(self) -> None:
        source_card = self._card(
            self.body,
            "Исходный прогон MOT-EXP1",
            "Выбери завершённый сбор активаций. Анализ читает NPZ и manifest, "
            "не изменяя исходную папку и не загружая модель повторно.",
        )
        source_card.pack(fill="x", pady=(0, 12))
        self.analysis_run_listbox = tk.Listbox(
            source_card,
            bg="#17131d",
            fg=TEXT,
            selectbackground=ROSE_DARK,
            selectforeground="#1c1420",
            relief="flat",
            height=4,
            font=("Consolas", 9),
        )
        self.analysis_run_listbox.pack(fill="x", padx=18, pady=(8, 10))
        actions = tk.Frame(source_card, bg=PANEL)
        actions.pack(fill="x", padx=18, pady=(0, 14))
        self._button(
            actions, "Обновить список", self._refresh_analysis_run_list, compact=True
        ).pack(side="left")
        self._button(
            actions, "Анализировать выбранный прогон",
            self._start_activation_analysis, primary=True, compact=True,
        ).pack(side="left", padx=(8, 0))
        self.analysis_status_var = tk.StringVar(
            value="Выбери успешный запуск MOT-EXP1."
        )
        tk.Label(
            source_card,
            textvariable=self.analysis_status_var,
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 9),
            justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 12))

        result_card = self._card(
            self.body,
            "Первичный анализ",
            "Grouped ridge linear probes · leave-one-group-out · сравнение по слоям",
        )
        result_card.pack(fill="both", expand=True)
        self.analysis_chart = tk.Canvas(
            result_card,
            height=250,
            bg="#1b1621",
            highlightthickness=0,
        )
        self.analysis_chart.pack(fill="x", padx=18, pady=(8, 8))
        self.analysis_result_text = tk.Text(
            result_card,
            height=7,
            bg="#1b1621",
            fg=TEXT,
            relief="flat",
            wrap="word",
            padx=14,
            pady=10,
            font=("Segoe UI", 9),
        )
        self.analysis_result_text.pack(fill="both", expand=True, padx=18, pady=(0, 14))
        self.analysis_result_text.insert(
            "1.0",
            "Здесь появятся лучшие слои по каждой исследуемой переменной, "
            "метрики grouped cross-validation и ограничения пилотной выборки.",
        )
        self.analysis_result_text.configure(state="disabled")
        self._refresh_analysis_run_list()
        if self.analysis_output_dir and self.analysis_output_dir.is_dir():
            self._render_analysis_result(self.analysis_output_dir)
        else:
            latest = self._latest_analysis_directory()
            if latest is not None:
                self.analysis_output_dir = latest
                self._render_analysis_result(latest)

    def _refresh_analysis_run_list(self) -> None:
        if not hasattr(self, "analysis_run_listbox"):
            return
        self.analysis_run_paths = []
        self.analysis_run_listbox.delete(0, "end")
        root = app_data_dir() / "runs"
        candidates = sorted(
            (path for path in root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
            reverse=True,
        ) if root.exists() else []
        for directory in candidates:
            try:
                metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (
                metadata.get("experiment") != "MOT-EXP1"
                or metadata.get("status") != "completed"
                or not (directory / "activations.npz").is_file()
                or not (directory / "scenario_manifest.json").is_file()
            ):
                continue
            summary = metadata.get("summary", {})
            summary = summary if isinstance(summary, dict) else {}
            scenarios = summary.get("scenario_count", "?")
            dataset_versions = summary.get(
                "dataset_versions", summary.get("scenario_dataset_versions", [])
            )
            dataset_label = (
                ", ".join(str(item) for item in dataset_versions)
                if isinstance(dataset_versions, list) and dataset_versions
                else str(metadata.get("scenario_set", "legacy/pilot"))
            )
            domains = summary.get("domain_count", summary.get("group_count", "?"))
            model = metadata.get("model_type") or "модель"
            self.analysis_run_paths.append(directory)
            self.analysis_run_listbox.insert(
                "end",
                f"{directory.name}  |  {dataset_label}  |  "
                f"{scenarios} сцен. / {domains} групп  |  {model}",
            )
        if self.analysis_run_paths:
            self.analysis_run_listbox.selection_set(0)
            self.analysis_status_var.set(
                f"Найдено завершённых наборов активаций: {len(self.analysis_run_paths)}."
            )
        else:
            self.analysis_status_var.set(
                "Подходящих прогонов пока нет. Сначала успешно выполни MOT-EXP1."
            )

    def _latest_analysis_directory(self) -> Path | None:
        root = app_data_dir() / "analyses"
        if not root.exists():
            return None
        candidates = sorted(
            (path for path in root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
            reverse=True,
        )
        for path in candidates:
            if (path / "analysis_summary.json").is_file():
                return path
        return None

    def _start_activation_analysis(self) -> None:
        if self.is_busy:
            return
        selection = self.analysis_run_listbox.curselection()
        if not selection or selection[0] >= len(self.analysis_run_paths):
            messagebox.showinfo(
                "Нет выбранного набора",
                "Выбери завершённый прогон MOT-EXP1 со сброшенными активациями.",
            )
            return
        if not self.engine.is_ready():
            messagebox.showwarning(
                "Нужен ML Engine",
                "Для анализа нужен подготовленный ML Engine с NumPy.",
            )
            return
        source_run = self.analysis_run_paths[selection[0]]
        confirmed = messagebox.askyesno(
            "Первичный анализ активаций",
            "Будут прочитаны сохранённые hidden states и рассчитаны grouped linear probes "
            "для валентности, неопределённости, агентности и компетентности, а также "
            "парные контрфактические сравнения при изменении одного фактора. "
            "Модель повторно не загружается. Исходные файлы не изменяются. Продолжить?",
        )
        if not confirmed:
            return
        analysis_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output = app_data_dir() / "analyses" / analysis_id
        output.mkdir(parents=True, exist_ok=True)
        self.analysis_status_var.set(f"Анализируется набор {source_run.name}…")
        self.events.write(
            "activation_analysis_started",
            {"source_run": source_run.name, "analysis_id": analysis_id},
        )
        self._set_busy(
            True,
            "Анализ активаций: читаю массивы и готовлю grouped linear probes…",
        )
        threading.Thread(
            target=self._run_activation_analysis_worker,
            args=(source_run, output),
            daemon=True,
        ).start()

    def _run_activation_analysis_worker(
        self, source_run: Path, output: Path
    ) -> None:
        worker = resource_path("worker/analyze_activations.py")
        log_path = output / "analysis-worker.log"
        error: str | None = None
        exit_code = 1
        try:
            if not worker.is_file():
                raise FileNotFoundError(f"Файл анализа не найден: {worker}")
            command = [
                str(self.engine.python_path),
                str(worker),
                "--run-dir",
                str(source_run),
                "--output",
                str(output),
            ]
            self._post_log("Запуск read-only анализа сохранённых активаций…")
            with log_path.open("w", encoding="utf-8") as log_stream:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    **hidden_process_options(),
                )
                assert process.stdout is not None
                for line in process.stdout:
                    clean = line.rstrip()
                    if not clean:
                        continue
                    log_stream.write(clean + "\n")
                    log_stream.flush()
                    self._handle_worker_line(clean, "Анализ")
                exit_code = process.wait()
            if exit_code != 0:
                error = "Анализатор завершился с ошибкой. Подробности находятся в analysis-worker.log."
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._post_log(f"ОШИБКА анализа: {error}")

        self.events.write(
            "activation_analysis_completed" if exit_code == 0 else "activation_analysis_failed",
            {
                "source_run": source_run.name,
                "analysis_directory": str(output),
                "exit_code": exit_code,
                "error": error[:1000] if error else None,
            },
        )
        self._post_ui(
            self._finish_activation_analysis,
            exit_code == 0,
            str(output),
            error,
        )

    def _finish_activation_analysis(
        self, success: bool, output: str, error: str | None = None
    ) -> None:
        self._set_busy(
            False,
            "Первичный анализ завершён." if success else "Анализ завершился с ошибкой.",
            success=success,
        )
        if success:
            self.analysis_output_dir = Path(output)
            self.analysis_status_var.set(
                "Отчёт готов. Исходные активации остались без изменений."
            )
            self.show_page("analysis")
            self._render_analysis_result(self.analysis_output_dir)
            self.events.write("activation_analysis_report_opened", {"directory": output})
        else:
            self.analysis_status_var.set("Не удалось выполнить анализ.")
            messagebox.showerror(
                "Ошибка анализа",
                (error or "Неизвестная ошибка.") + f"\n\nРабочая папка:\n{output}",
            )

    def _render_analysis_result(self, directory: Path) -> None:
        if not hasattr(self, "analysis_result_text"):
            return
        summary_path = directory / "analysis_summary.json"
        if not summary_path.is_file():
            return
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            summary = payload["summary"]
            metrics = payload["layer_metrics"]
            counterfactual_metrics = payload.get("counterfactual_metrics", [])
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            self.analysis_result_text.configure(state="normal")
            self.analysis_result_text.delete("1.0", "end")
            self.analysis_result_text.insert("1.0", f"Не удалось прочитать отчёт: {exc}")
            self.analysis_result_text.configure(state="disabled")
            return

        lines = [
            f"Набор: {', '.join(summary.get('dataset_versions', summary.get('scenario_dataset_versions', []))) or 'не указан'}",
            f"Сценариев: {summary['scenario_count']} · Групп: {summary['group_count']} · "
            f"Доменов: {summary.get('domain_count', len(summary.get('domains', [])) or summary['group_count'])} · "
            f"Слоёв: {summary['transformer_layer_count']}",
            "",
            "Лучшие слои по balanced accuracy:",
        ]
        for result in summary["targets"].values():
            score = result["balanced_accuracy"]
            baseline = result["chance_balanced_accuracy"]
            separation = result["separation_rms"]
            separation_text = f"{separation:.3f}" if isinstance(separation, (int, float)) else "н/д"
            ci = result.get("fold_balanced_accuracy_ci95", [0.0, 0.0])
            ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if len(ci) == 2 else "н/д"
            lines.append(
                f"• {result['label']}: {result['layer_name']} · "
                f"BA {score:.3f} (baseline {baseline:.3f}) · "
                f"macro-F1 {result.get('macro_f1', 0.0):.3f} · "
                f"95% CI {ci_text} · "
                f"разброс по группам {result.get('fold_balanced_accuracy_std', 0.0):.3f} · "
                f"separation RMS {separation_text}"
            )
        cf_summary = summary.get("counterfactual_summary", {})
        lines.extend(["", "Парный контрфактический анализ:"])
        if cf_summary.get("status") == "available":
            lines.append(
                f"• {cf_summary.get('contrast_count', 0)} контрастов · "
                f"{cf_summary.get('pair_count', 0)} парных сравнений · "
                f"{len(counterfactual_metrics)} оценок по слоям. Подробности: counterfactual_metrics.csv"
            )
            for item in cf_summary.get("contrasts", []):
                median = item.get("median_loo_domain_cosine_across_layers")
                median_text = f"{median:.3f}" if isinstance(median, (int, float)) else "н/д"
                lines.append(
                    f"  {item['label']} ({item['from_label']} → {item['to_label']}): "
                    f"медиана LO(D)O cosine по слоям {median_text}"
                )
        else:
            lines.append(str(cf_summary.get("message", "Недоступен для этого набора.")))
        lines.extend(
            [
                "",
                summary["warning"],
                "",
                f"Файлы отчёта: {directory}",
                "analysis_summary.json · layer_metrics.csv · counterfactual_metrics.csv · report.md · analysis-worker.log",
            ]
        )
        self.analysis_result_text.configure(state="normal")
        self.analysis_result_text.delete("1.0", "end")
        self.analysis_result_text.insert("1.0", "\n".join(lines))
        self.analysis_result_text.configure(state="disabled")
        self._draw_analysis_chart(metrics, summary["transformer_layer_count"])

    def _draw_analysis_chart(
        self, metrics: list[dict[str, Any]], transformer_layer_count: int
    ) -> None:
        canvas = self.analysis_chart
        canvas.delete("all")
        width = max(canvas.winfo_width(), 720)
        height = 250
        canvas.configure(height=height)
        left, right, top, bottom = 54, width - 190, 24, height - 38
        plot_height = bottom - top
        plot_width = right - left
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = bottom - tick * plot_height
            canvas.create_line(left, y, right, y, fill="#493b4e", dash=(2, 4))
            canvas.create_text(
                left - 10, y, text=f"{tick:.2f}", fill=MUTED,
                anchor="e", font=("Segoe UI", 8),
            )
        canvas.create_text(
            left, 10, text="Balanced accuracy по слоям",
            fill=TEXT, anchor="w", font=("Segoe UI Semibold", 9),
        )
        if transformer_layer_count > 0:
            for layer in (0, transformer_layer_count):
                x = left + layer / transformer_layer_count * plot_width
                canvas.create_text(
                    x, bottom + 16,
                    text="Emb." if layer == 0 else str(layer),
                    fill=MUTED, font=("Segoe UI", 8),
                )
        colors = {
            "valence": ROSE,
            "uncertainty": MINT,
            "agency": GOLD,
            "competence": "#a8a9e8",
        }
        labels = {
            "valence": "Валентность",
            "uncertainty": "Неопределённость",
            "agency": "Агентность",
            "competence": "Компетентность",
        }
        for target, color in colors.items():
            rows = sorted(
                (row for row in metrics if row["target"] == target),
                key=lambda row: row["layer_index"],
            )
            if not rows:
                continue
            points: list[float] = []
            for row in rows:
                x = left + (
                    row["layer_index"] / max(1, transformer_layer_count)
                ) * plot_width
                y = bottom - float(row["balanced_accuracy"]) * plot_height
                points.extend([x, y])
            if len(points) >= 4:
                canvas.create_line(*points, fill=color, width=2, smooth=False)
            last_x = right + 12
            last_y = top + list(colors).index(target) * 24
            canvas.create_line(last_x, last_y, last_x + 18, last_y, fill=color, width=3)
            canvas.create_text(
                last_x + 24, last_y, text=labels[target], fill=TEXT,
                anchor="w", font=("Segoe UI", 8),
            )

    def _page_journal(self) -> None:
        card = self._card(
            self.body, "Журнал событий",
            "Технические события приложения. Тексты личных переписок здесь не сохраняются.",
        )
        card.pack(fill="both", expand=True)
        text = tk.Text(
            card, bg="#17131d", fg=TEXT, relief="flat", wrap="word",
            padx=14, pady=12, font=("Consolas", 9),
        )
        text.pack(fill="both", expand=True, padx=18, pady=12)
        for event in self.events.read_recent():
            timestamp = event.get("timestamp", "")
            name = event.get("event", "event")
            details = json.dumps(event.get("details", {}), ensure_ascii=False)
            text.insert("end", f"{timestamp}  {name}\n  {details}\n\n")
        text.configure(state="disabled")

    @staticmethod
    def _info_line(parent: tk.Widget, label: str, value: str) -> None:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=18, pady=5)
        tk.Label(row, text=label, bg=PANEL, fg=MUTED, width=19, anchor="w",
                 font=("Segoe UI", 9)).pack(side="left")
        tk.Label(row, text=value, bg=PANEL, fg=TEXT, anchor="w",
                 font=("Segoe UI Semibold", 9), wraplength=300, justify="left").pack(
            side="left", fill="x", expand=True
        )

    def choose_model(self) -> None:
        selected = filedialog.askdirectory(title="Выбери папку модели Transformers")
        if selected:
            self.model_path.set(selected)
            self.settings["model_path"] = selected
            self.settings_store.save(self.settings)
            self.last_inspection = None
            self.status_var.set("Папка модели выбрана. Проверь её перед экспериментом.")
            self.events.write("model_directory_selected", {"path": selected})
            if self.page == "overview":
                self.show_page("overview")
            elif self.page == "model":
                self.show_page("model")

    def choose_gguf(self) -> None:
        selected = filedialog.askopenfilename(
            title="Выбери файл GGUF",
            filetypes=[("Модели GGUF", "*.gguf"), ("Все файлы", "*.*")],
        )
        if selected:
            self.gguf_path.set(selected)
            self.settings["gguf_path"] = selected
            self.settings_store.save(self.settings)
            self.last_gguf_inspection = None
            self.last_gguf_report_text = None
            self.status_var.set("GGUF-файл выбран. Прочитай его метаданные.")
            self.events.write("gguf_file_selected", {"path": selected})

    def inspect_gguf(self) -> None:
        if self.is_busy:
            return
        path = self.gguf_path.get().strip()
        if not path:
            messagebox.showinfo("GGUF не выбран", "Сначала укажи файл GGUF.")
            return
        inspection = inspect_gguf_file(path, calculate_sha256=False)
        self._display_gguf_inspection(inspection)

    def calculate_gguf_sha256(self) -> None:
        if self.is_busy:
            return
        path = self.gguf_path.get().strip()
        if not path:
            messagebox.showinfo("GGUF не выбран", "Сначала укажи файл GGUF.")
            return
        try:
            file_size_gb = Path(path).stat().st_size / (1024**3)
        except OSError as exc:
            messagebox.showwarning("GGUF недоступен", str(exc))
            return
        confirmed = messagebox.askyesno(
            "Полный SHA-256",
            f"Будет последовательно прочитан весь GGUF-файл ({file_size_gb:.2f} GiB). "
            "Это может занять время и создать нагрузку на диск, но не загружает веса "
            "в RAM или VRAM. Продолжить?",
        )
        if not confirmed:
            return
        self._set_busy(True, "Вычисляю SHA-256 GGUF. Читаю файл последовательно…")
        threading.Thread(
            target=self._gguf_sha256_worker,
            args=(path,),
            daemon=True,
        ).start()

    def _gguf_sha256_worker(self, path: str) -> None:
        inspection = inspect_gguf_file(path, calculate_sha256=True)
        self._post_ui(self._finish_gguf_sha256, inspection)

    def _finish_gguf_sha256(self, inspection: GGUFInspection) -> None:
        message = (
            "SHA-256 GGUF рассчитан."
            if inspection.valid and inspection.sha256
            else "Не удалось рассчитать SHA-256 GGUF."
        )
        self._set_busy(False, message, success=inspection.valid and inspection.sha256 is not None)
        self._display_gguf_inspection(inspection)
        if inspection.valid and inspection.sha256:
            self.status_var.set("SHA-256 рассчитан. Хэш отображён в паспорте GGUF.")
        elif not inspection.valid:
            self.status_var.set("Не удалось рассчитать SHA-256 GGUF.")

    def copy_gguf_report(self) -> None:
        report_text = self.last_gguf_report_text
        if not report_text:
            messagebox.showinfo(
                "Нет отчёта GGUF",
                "Сначала прочитай метаданные выбранного GGUF-файла.",
            )
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(report_text)
            # Flush Tk's clipboard ownership before returning from the button callback.
            self.update()
        except tk.TclError as exc:
            messagebox.showwarning(
                "Не удалось скопировать отчёт",
                f"Не удалось поместить отчёт в буфер обмена: {exc}",
            )
            return
        self.status_var.set("Отчёт GGUF скопирован в буфер обмена.")

    def _display_gguf_inspection(self, inspection: GGUFInspection) -> None:
        self.last_gguf_inspection = inspection
        self.events.write(
            "gguf_inspected",
            {
                "valid": inspection.valid,
                "architecture": inspection.architecture,
                "file_type": inspection.file_type_label,
                "tensor_count": inspection.tensor_count,
                "file_size_bytes": inspection.file_size_bytes,
                "sha256_calculated": inspection.sha256 is not None,
                "sha256": inspection.sha256,
            },
        )

        tensor_types = ", ".join(
            f"{name}: {count}" for name, count in inspection.tensor_type_counts.items()
        ) or "не определены"
        report = [
            f"Файл: {inspection.path}",
            f"Результат: {'ЗАГОЛОВОК И МЕТАДАННЫЕ ПРОЧИТАНЫ' if inspection.valid else 'ОШИБКА ЧТЕНИЯ'}",
            f"Размер файла: {inspection.file_size_gb:.3f} GiB ({inspection.file_size_bytes} bytes)",
            f"Версия GGUF: {inspection.version}",
            f"Порядок байтов: {inspection.byte_order}",
            f"Архитектура: {inspection.architecture}",
            f"Имя модели в метаданных: {inspection.name}",
            f"Базовое имя: {inspection.basename}",
            f"Размерная метка: {inspection.size_label}",
            f"File type: {inspection.file_type_label} ({inspection.file_type})",
            f"Quantization version: {inspection.quantization_version}",
            f"Tensor data alignment: {inspection.alignment} bytes",
            f"Блоков: {inspection.block_count}",
            f"Embedding length: {inspection.embedding_length}",
            f"Context length: {inspection.context_length}",
            f"Vocab size: {inspection.vocab_size}",
            f"Attention heads: {inspection.attention_head_count}",
            f"KV heads: {inspection.attention_head_count_kv}",
            f"Тензоров: {inspection.tensor_count}",
            f"Типы тензоров: {tensor_types}",
            f"Tokenizer model: {inspection.tokenizer_model}",
            f"Tokenizer pre: {inspection.tokenizer_pre}",
            f"Chat template: {'есть' if inspection.chat_template_present else 'нет'} "
            f"({inspection.chat_template_length} символов)",
            f"Источник checkpoint (repo): {inspection.source_repo_url}",
            f"Источник/публикация: {inspection.source_url}",
            f"Репозиторий конвертированного GGUF: {inspection.converted_repo_url}",
            f"Кто квантовал: {inspection.quantized_by}",
            f"URL модели: {inspection.model_url}",
            f"Base model count: {inspection.base_model_count}",
            f"Base model metadata: {inspection.base_model_name}",
            f"Base model repo: {inspection.base_model_repo_url}",
            f"Language metadata: {', '.join(inspection.languages) or 'не указаны'}",
            f"Fine-tune metadata: {inspection.finetune}",
            f"License metadata: {inspection.license_name or inspection.license}",
            f"Split: {inspection.split_number}/{inspection.split_count}",
            f"SHA-256: {inspection.sha256 or 'не вычислялся'}",
            "",
            "Ограничение: эти метаданные не подтверждают фактическое происхождение, "
            "Base/Instruct-статус или адаптацию модели. Их нужно сопоставить с источником "
            "конверсии и контрольной суммой.",
            "GGUF-паспорт не проверяет целостность tensor payload, не загружает модель "
            "и не разрешает запуск MOT-EXP1: текущий capture worker по-прежнему ожидает HF Transformers.",
            "",
        ]
        report.extend(f"ОШИБКА: {item}" for item in inspection.errors)
        report.extend(f"ПРЕДУПРЕЖДЕНИЕ: {item}" for item in inspection.warnings)
        report_text = "\n".join(report)
        self.last_gguf_report_text = report_text

        if self.page == "model" and hasattr(self, "model_details"):
            self.model_details.configure(state="normal")
            self.model_details.delete("1.0", "end")
            self.model_details.insert("1.0", report_text)
            self.model_details.configure(state="disabled")

        if inspection.valid:
            self.status_var.set("Метаданные GGUF прочитаны. Веса модели не загружались.")
        else:
            self.status_var.set("Не удалось прочитать GGUF.")
            messagebox.showwarning("Проверка GGUF", report_text)

    def inspect_model(self) -> None:
        path = self.model_path.get().strip()
        if not path:
            messagebox.showinfo("Модель не выбрана", "Сначала укажи папку локальной модели.")
            return
        inspection = inspect_model_directory(path)
        self.last_inspection = inspection
        self.events.write(
            "model_inspected",
            {
                "valid": inspection.valid,
                "model_type": inspection.model_type,
                "num_hidden_layers": inspection.num_hidden_layers,
                "weight_file_count": len(inspection.weight_files),
            },
        )
        report = [
            f"Папка: {inspection.path}",
            f"Результат: {'ГОТОВА К ПРОВЕРКЕ ДВИЖКОМ' if inspection.valid else 'ЕСТЬ ПРОБЛЕМЫ'}",
            f"model_type: {inspection.model_type}",
            f"architectures: {', '.join(inspection.architectures) or 'не указаны'}",
            f"hidden_size: {inspection.hidden_size}",
            f"num_hidden_layers: {inspection.num_hidden_layers}",
            f"vocab_size: {inspection.vocab_size}",
            f"Файлы весов: {len(inspection.weight_files)}",
            f"Суммарный размер весов: {inspection.weight_size_gb:.2f} GB",
            f"Файлы токенизатора: {', '.join(inspection.tokenizer_files) or 'не найдены'}",
            "",
        ]
        report.extend(f"ОШИБКА: {item}" for item in inspection.errors)
        report.extend(f"ПРЕДУПРЕЖДЕНИЕ: {item}" for item in inspection.warnings)
        report_text = "\n".join(report)
        if self.page == "model":
            self.model_details.configure(state="normal")
            self.model_details.delete("1.0", "end")
            self.model_details.insert("1.0", report_text)
            self.model_details.configure(state="disabled")
        if self.page == "overview" and hasattr(self, "model_status"):
            self.model_status.configure(
                text=("✓ " if inspection.valid else "⚠ ")
                + f"{inspection.model_type or 'Неизвестная архитектура'} · "
                + f"{inspection.num_hidden_layers or '?'} слоёв · "
                + f"{inspection.weight_size_gb:.2f} GB весов",
                fg=MINT if inspection.valid else GOLD,
            )
        self.status_var.set("Проверка модели завершена." if inspection.valid else "Найдены проблемы в каталоге модели.")
        if not inspection.valid:
            messagebox.showwarning("Проверка модели", report_text)

    def install_engine(self) -> None:
        if self.is_busy:
            return
        if self.engine.is_ready():
            self.check_engine_readiness()
            return
        confirmed = messagebox.askyesno(
            "Подготовка ML Engine",
            "Будет создано отдельное окружение Python и загружены PyTorch с CUDA 12.8 "
            "и Transformers. Загрузка может занять несколько гигабайт. "
            "Системный Python и папка модели не изменяются. Продолжить?",
        )
        if not confirmed:
            self._set_busy(False, "Подготовка ML Engine отменена.")
            return
        self.events.write("engine_setup_started")
        self._set_busy(True, "Подготавливаю ML Engine. Это может занять несколько минут…")
        threading.Thread(target=self._install_engine_worker, daemon=True).start()

    def _install_engine_worker(self) -> None:
        try:
            self.engine.prepare(lambda line: self._post_log(line))
            self._post_ui(self._finish_engine, None)
        except Exception as exc:
            self._post_ui(self._finish_engine, str(exc))

    def _finish_engine(self, error: str | None) -> None:
        if error:
            self.status_var.set("Не удалось подготовить ML Engine.")
            self.events.write("engine_setup_failed", {"error": error[:1000]})
            self._append_log(f"ОШИБКА: {error}")
            self._set_busy(False, "Подготовка ML Engine завершилась ошибкой.", success=False)
            messagebox.showerror("Ошибка подготовки ML Engine", error)
            self.refresh_status()
        else:
            self.events.write("engine_setup_completed")
            self._set_busy(False, "ML Engine установлен. Выполняю контрольную проверку…", success=True)
            self.refresh_status()
            self.check_engine_readiness()

    def refresh_status(self) -> None:
        ready = self.engine.is_ready()
        self.engine_badge.configure(
            text="ML Engine: готов" if ready else "ML Engine: не подготовлен",
            fg=MINT if ready else GOLD,
        )
        if ready:
            self.engine_detail_var.set(
                "Изолированное окружение обнаружено. Нажми «Проверить готовность», "
                "чтобы проверить импорты библиотек и CUDA."
            )
        else:
            self.engine_detail_var.set(
                "ML Engine ещё не подготовлен. Нажми «Подготовить ML Engine»."
            )

    def check_engine_readiness(self) -> None:
        if self.is_busy:
            return
        self.events.write("engine_diagnostic_started")
        self._set_busy(True, "Проверяю PyTorch, Transformers и доступность CUDA…")
        threading.Thread(target=self._engine_diagnostic_worker, daemon=True).start()

    def _engine_diagnostic_worker(self) -> None:
        try:
            report = self.engine.diagnose()
        except Exception as exc:
            report = {
                "ready": False,
                "cuda_available": False,
                "message": f"Ошибка диагностики ML Engine: {exc}",
            }
        self._post_ui(self._finish_engine_diagnostic, report)

    def _finish_engine_diagnostic(self, report: dict[str, object]) -> None:
        ready = bool(report.get("ready"))
        cuda = bool(report.get("cuda_available"))
        self.engine_badge.configure(
            text="ML Engine: готов" if ready else "ML Engine: ошибка",
            fg=MINT if ready and cuda else (GOLD if ready else RED),
        )
        details = []
        for key, label in (
            ("torch", "PyTorch"),
            ("transformers", "Transformers"),
            ("accelerate", "Accelerate"),
            ("cuda_version", "CUDA"),
            ("gpu", "GPU"),
        ):
            value = report.get(key)
            if value:
                details.append(f"{label}: {value}")
        if ready:
            details.append("CUDA доступна" if cuda else "CUDA недоступна — CPU режим")
        message = str(report.get("message", "Проверка завершена."))
        self.engine_detail_var.set(" · ".join(details) if details else message)
        self.events.write(
            "engine_diagnostic_completed" if ready else "engine_diagnostic_failed",
            {
                "ready": ready,
                "cuda_available": cuda,
                "torch": report.get("torch"),
                "transformers": report.get("transformers"),
                "gpu": report.get("gpu"),
                "message": message[:1000],
            },
        )
        self._set_busy(False, message, success=ready)
        if ready:
            messagebox.showinfo("Проверка ML Engine", message)
        else:
            messagebox.showerror("Проверка ML Engine", message)

    def _set_experiment_state(self, code: str, message: str, color: str) -> None:
        if not hasattr(self, "experiment_states"):
            self.experiment_states = {}
        self.experiment_states[code] = (message, color)
        labels = getattr(self, "experiment_status_labels", {})
        label = labels.get(code)
        if label is not None:
            try:
                if label.winfo_exists():
                    label.configure(text=message, fg=color)
            except tk.TclError:
                pass

    def _get_model_for_experiment(self, code: str) -> ModelInspection | None:
        path = self.model_path.get().strip()
        if not path:
            self._set_experiment_state(code, "Нужна модель", GOLD)
            self.status_var.set(f"{code}: сначала выбери папку модели.")
            messagebox.showinfo("Модель не выбрана", "Сначала укажи папку локальной модели.")
            return None

        inspection = inspect_model_directory(path)
        self.last_inspection = inspection
        self.events.write(
            "model_inspected",
            {
                "valid": inspection.valid,
                "model_type": inspection.model_type,
                "num_hidden_layers": inspection.num_hidden_layers,
                "weight_file_count": len(inspection.weight_files),
            },
        )
        if not inspection.valid:
            details = "\n".join(inspection.errors) or "Каталог модели не прошёл проверку."
            self._set_experiment_state(code, "Ошибка модели", RED)
            self.status_var.set(f"{code}: каталог модели не прошёл проверку.")
            messagebox.showerror("Проверка модели", details)
            return None
        return inspection

    def run_dyn4a_validation(self) -> None:
        """Run the fixed DYN-4A CUDA reproducibility protocol from the GUI."""
        if self.is_busy:
            return
        if not self.engine.is_ready():
            self._set_experiment_state("DYN-4A", "Сначала ML Engine", GOLD)
            messagebox.showwarning(
                "Нужен ML Engine",
                "Сначала подготовь ML Engine на вкладке «Обзор».",
            )
            return

        worker = resource_path("worker/run_dyn4a_validation.py")
        if not worker.is_file():
            self._set_experiment_state("DYN-4A", "Worker не найден", RED)
            messagebox.showerror(
                "DYN-4A недоступен",
                f"В сборке Workbench не найден встроенный worker:\n{worker}",
            )
            return

        confirmed = messagebox.askyesno(
            "DYN-4A · проверка воспроизводимости",
            "Workbench автоматически проверит Python, PyTorch, CUDA и RTX 4060, "
            "затем выполнит три запуска с seed 17, 29 и 43.\n\n"
            "Для каждого запуска: 900 шагов, batch 64, проверка задержек 1 и 4, "
            "сохранение и повторная загрузка checkpoint.\n\n"
            "Qwen и другие языковые модели не загружаются. "
            "Ожидаемая длительность — около 1–3 минут. Продолжить?",
        )
        if not confirmed:
            self._set_experiment_state("DYN-4A", "Отменено", MUTED)
            return

        self._set_experiment_state("DYN-4A", "Выполняется…", GOLD)
        self._set_busy(True, "DYN-4A: проверяю GPU и запускаю три seed…")
        self.events.write(
            "dyn4a_validation_started",
            {
                "seeds": [17, 29, 43],
                "steps": 900,
                "batch_size": 64,
                "device": "cuda",
                "qwen_loaded": False,
            },
        )
        threading.Thread(
            target=self._run_dyn4a_validation_worker,
            args=(worker,),
            daemon=True,
        ).start()

    def run_dyn4b_bridge(self) -> None:
        """Preflight and optionally run the first frozen-language DYN-4B pilot."""
        if self.is_busy:
            return
        inspection = self._get_model_for_experiment("DYN-4B-1")
        if inspection is None:
            return
        if str(inspection.model_type).lower() != "qwen3":
            self._set_experiment_state("DYN-4B-1", "Нужна Qwen3", GOLD)
            messagebox.showwarning(
                "DYN-4B-1 · модель не подходит",
                "Для первого language bridge pilot выбери локальную папку Qwen3-1.7B-Base. "
                "Текущий каталог будет открыт только для чтения; его веса не изменяются.",
            )
            return
        if not self.engine.is_ready():
            self._set_experiment_state("DYN-4B-1", "Сначала ML Engine", GOLD)
            messagebox.showwarning(
                "Нужен ML Engine",
                "Сначала подготовь ML Engine на вкладке «Обзор».",
            )
            return

        worker = resource_path("worker/run_dyn4b_language_bridge.py")
        if not worker.is_file():
            self._set_experiment_state("DYN-4B-1", "Worker не найден", RED)
            messagebox.showerror(
                "DYN-4B-1 недоступен",
                f"В сборке Workbench не найден встроенный worker:\n{worker}",
            )
            return

        confirmed = messagebox.askyesno(
            "DYN-4B-1 · предварительная проверка",
            "Сначала проверю выбранную локальную модель, токенизатор, CUDA и свободную память. "
            "На этом этапе веса Qwen НЕ загружаются и обучение не начинается.\n\n"
            f"Выбранный каталог:\n{inspection.path}\n\n"
            "Убедись, что это именно Qwen3-1.7B-Base. Продолжить preflight?",
        )
        if not confirmed:
            self._set_experiment_state("DYN-4B-1", "Отменено", MUTED)
            return

        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output = app_data_dir() / "runs" / f"DYN4B_PREFLIGHT_{run_id}"
        output.mkdir(parents=True, exist_ok=True)
        self._set_experiment_state("DYN-4B-1", "Preflight…", GOLD)
        self._set_busy(True, "DYN-4B-1: проверяю модель и свободные ресурсы…")
        self.events.write(
            "dyn4b_preflight_started",
            {
                "model_type": inspection.model_type,
                "model_path": inspection.path,
                "weights_loaded": False,
            },
        )
        threading.Thread(
            target=self._run_dyn4b_preflight_worker,
            args=(inspection, worker, output),
            daemon=True,
        ).start()

    def _run_dyn4b_preflight_worker(
        self,
        inspection: ModelInspection,
        worker: Path,
        output: Path,
    ) -> None:
        log_file = output / "preflight.log"
        exit_code = 1
        error: str | None = None
        payload: dict[str, Any] = {}
        try:
            command = [
                str(self.engine.python_path),
                str(worker),
                "--model",
                inspection.path,
                "--output",
                str(output),
                "--preflight-only",
            ]
            self._post_log("DYN-4B-1: запускаю preflight без загрузки весов Qwen…")
            with log_file.open("w", encoding="utf-8") as log_stream:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    **hidden_process_options(),
                )
                assert process.stdout is not None
                for line in process.stdout:
                    clean = line.rstrip()
                    if not clean:
                        continue
                    log_stream.write(clean + "\n")
                    log_stream.flush()
                    self._handle_worker_line(clean, "DYN-4B-1 preflight")
                exit_code = process.wait()
            preflight_path = output / "preflight.json"
            if preflight_path.is_file():
                payload = json.loads(preflight_path.read_text(encoding="utf-8"))
            if exit_code not in (0, 3):
                tail = log_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()[-25:]
                error = "Preflight worker завершился с ошибкой.\n" + "\n".join(tail)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._post_log(f"ОШИБКА DYN-4B-1 preflight: {error}")

        self._post_ui(
            self._finish_dyn4b_preflight,
            inspection,
            worker,
            str(output),
            exit_code == 0,
            payload,
            error,
        )

    def _finish_dyn4b_preflight(
        self,
        inspection: ModelInspection,
        worker: Path,
        output: str,
        success: bool,
        payload: dict[str, Any],
        error: str | None,
    ) -> None:
        can_run = bool(payload.get("can_run"))
        if not success or not can_run:
            self._set_experiment_state("DYN-4B-1", "Preflight остановил запуск", GOLD)
            self._set_busy(
                False,
                "DYN-4B-1: веса модели не загружались; pilot не запущен.",
                success=False,
            )
            if error:
                messagebox.showerror("DYN-4B-1 · ошибка preflight", error)
            else:
                free_vram = float(payload.get("free_vram_bytes", 0)) / (1024**3)
                needed_vram = float(
                    payload.get("estimated_required_vram_bytes", 0)
                ) / (1024**3)
                available_ram = payload.get("available_ram_bytes")
                free_ram = (
                    float(available_ram) / (1024**3)
                    if available_ram is not None else None
                )
                required_ram = float(payload.get("required_ram_bytes", 0)) / (1024**3)
                ram_status = (
                    f"{free_ram:.2f} GiB / минимум {required_ram:.2f} GiB"
                    if free_ram is not None else "не удалось определить"
                )
                messagebox.showwarning(
                    "DYN-4B-1 · недостаточно ресурсов",
                    "Preflight не разрешил загрузку модели. Веса Qwen не загружались.\n\n"
                    f"GPU: {payload.get('gpu', 'не определён')}\n"
                    f"Свободная VRAM: {free_vram:.2f} GiB\n"
                    f"Оценочный резерв VRAM: {needed_vram:.2f} GiB\n"
                    f"Свободная RAM: {ram_status}\n\n"
                    "Закрой ресурсоёмкие приложения и повтори preflight. "
                    f"Отчёт сохранён здесь:\n{output}",
                )
            return

        profile = payload.get("model_profile", {})
        free_vram = float(payload.get("free_vram_bytes", 0)) / (1024**3)
        needed_vram = float(
            payload.get("estimated_required_vram_bytes", 0)
        ) / (1024**3)
        weight_gib = float(profile.get("weight_bytes_total", 0)) / (1024**3)
        available_ram = payload.get("available_ram_bytes")
        required_ram = float(payload.get("required_ram_bytes", 0)) / (1024**3)
        ram_text = (
            f"{float(available_ram) / (1024**3):.2f} GiB / минимум {required_ram:.2f} GiB"
            if available_ram is not None else "не удалось определить"
        )
        confirmed = messagebox.askyesno(
            "DYN-4B-1 · ресурсы проверены",
            "Preflight завершён. Теперь можно запустить ограниченный pilot.\n\n"
            f"Модель: {profile.get('architectures', ['Qwen3'])[0]}\n"
            f"Hidden size / layers: {profile.get('hidden_size')} / "
            f"{profile.get('num_hidden_layers')}\n"
            f"Размер файлов весов: {weight_gib:.2f} GiB\n"
            f"Свободная VRAM сейчас: {free_vram:.2f} GiB\n"
            f"Оценочный требуемый резерв: {needed_vram:.2f} GiB\n"
            f"Свободная RAM: {ram_text}\n\n"
            "Pilot: 128 train / 32 dev / 64 held-out, 300 шагов, seed 17. "
            "Qwen загружается локально в FP16 и остаётся полностью frozen; "
            "обучаются только новый Core и небольшой adapter. "
            "Модельные веса не изменяются. Продолжить и загрузить Qwen?",
        )
        if not confirmed:
            self._set_experiment_state("DYN-4B-1", "Preflight готов · запуск отменён", MUTED)
            self._set_busy(False, "DYN-4B-1: preflight завершён, GPU запуск не выполнялся.")
            return

        self._set_experiment_state("DYN-4B-1", "Выполняется…", GOLD)
        self._set_busy(True, "DYN-4B-1: загружаю frozen Qwen и подготавливаю hidden states…")
        self.events.write(
            "dyn4b_pilot_started",
            {
                "model_type": inspection.model_type,
                "model_path": inspection.path,
                "qwen_weights_frozen": True,
                "preflight_output": output,
                "seed": 17,
                "train_steps": 300,
                "train_count": 128,
                "dev_count": 32,
                "held_out_count": 64,
            },
        )
        threading.Thread(
            target=self._run_experiment_worker,
            args=(
                "DYN-4B-1",
                inspection,
                "worker/run_dyn4b_language_bridge.py",
                [],
                {
                    "language_probe": "Qwen3-1.7B-Base (frozen local probe)",
                    "qwen_weights_changed": False,
                    "preflight_directory": output,
                    "pilot_seed": 17,
                    "training_steps": 300,
                    "scenario_type": "synthetic Russian conflicting memory",
                },
            ),
            daemon=True,
        ).start()

    def _run_dyn4a_validation_worker(self, worker: Path) -> None:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output = app_data_dir() / "runs" / f"DYN4A_{run_id}"
        output.mkdir(parents=True, exist_ok=True)
        run_file = output / "run.json"
        log_file = output / "worker.log"
        run_metadata: dict[str, Any] = {
            "run_id": run_id,
            "experiment": "DYN-4A CUDA multi-seed validation",
            "started_at": datetime.now(UTC).isoformat(),
            "model_type": "Synthetic Temporal Memory Core (без LLM)",
            "status": "running",
            "worker": "worker/run_dyn4a_validation.py",
            "seeds": [17, 29, 43],
            "protocol": {
                "steps": 900,
                "batch_size": 64,
                "num_symbols": 4,
                "num_pairs": 2,
                "max_delay_steps": 4,
                "learning_rate": 0.001,
                "evaluation_batches": 16,
                "device": "cuda",
            },
        }
        run_file.write_text(
            json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        exit_code = 1
        error: str | None = None
        try:
            if not worker.is_file():
                raise FileNotFoundError(f"Файл DYN-4A worker не найден: {worker}")
            command = [
                str(self.engine.python_path),
                str(worker),
                "--output",
                str(output),
            ]
            self._post_log("Запуск встроенного DYN-4A CUDA orchestrator…")
            with log_file.open("w", encoding="utf-8") as log_stream:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    **hidden_process_options(),
                )
                assert process.stdout is not None
                for line in process.stdout:
                    clean = line.rstrip()
                    if not clean:
                        continue
                    log_stream.write(clean + "\n")
                    log_stream.flush()
                    self._handle_worker_line(clean, "DYN-4A")
                exit_code = process.wait()
            if exit_code != 0:
                tail = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
                error = "DYN-4A завершился с ошибкой.\n" + "\n".join(tail)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._post_log(f"ОШИБКА DYN-4A: {error}")

        summary_path = output / "summary.json"
        if summary_path.is_file():
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
                run_metadata["summary"] = {
                    "seeds_completed": payload.get("seeds_completed", []),
                    "all_checkpoint_round_trips_exact": payload.get(
                        "all_checkpoint_round_trips_exact", False
                    ),
                    "gate_status": payload.get("gate_status", "OPEN"),
                    "status": payload.get("status", "unknown"),
                }
            except (OSError, json.JSONDecodeError, AttributeError) as exc:
                run_metadata["summary_error"] = str(exc)

        run_metadata["status"] = "completed" if exit_code == 0 else "failed"
        run_metadata["finished_at"] = datetime.now(UTC).isoformat()
        run_metadata["exit_code"] = exit_code
        if error:
            run_metadata["error"] = error[:3000]
        run_file.write_text(
            json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.events.write(
            "dyn4a_validation_completed" if exit_code == 0 else "dyn4a_validation_failed",
            {
                "run_id": run_id,
                "exit_code": exit_code,
                "output_directory": str(output),
                "error": error[:1000] if error else None,
            },
        )
        self._post_ui(
            self._finish_dyn4a_validation,
            exit_code == 0,
            str(output),
            error,
        )

    def _finish_dyn4a_validation(
        self, success: bool, output: str, error: str | None = None
    ) -> None:
        if success:
            self._set_experiment_state("DYN-4A", "Данные готовы · нужна оценка", MINT)
            self._set_busy(
                False,
                "DYN-4A: три seed завершены. Gate остаётся открытым до научной оценки.",
                success=True,
            )
            messagebox.showinfo(
                "DYN-4A · результаты готовы",
                "Три запуска завершены, checkpoint каждого seed повторно загружен.\n\n"
                "Автоматизация не закрывает исследовательский gate автоматически.\n\n"
                f"Результаты и общая таблица:\n{output}",
            )
        else:
            self._set_experiment_state("DYN-4A", "Ошибка", RED)
            self._set_busy(False, "DYN-4A завершился с ошибкой.", success=False)
            messagebox.showerror(
                "Ошибка DYN-4A",
                (error or "Неизвестная ошибка.") + f"\n\nРезультаты и журнал:\n{output}",
            )
        self.show_page("results")

    def run_model_check(self) -> None:
        if self.is_busy:
            return
        inspection = self._get_model_for_experiment("MOT-EXP0")
        if inspection is None:
            return
        if not self.engine.is_ready():
            self._set_experiment_state("MOT-EXP0", "Сначала ML Engine", GOLD)
            messagebox.showwarning(
                "Нужен ML Engine",
                "Сначала подготовь ML Engine на вкладке «Обзор».",
            )
            return
        confirmed = messagebox.askyesno(
            "MOT-EXP0 · проверка модели",
            "Приложение загрузит токенизатор и Qwen3, затем выполнит контрольный "
            "forward pass с hidden states. Веса модели не изменяются. Продолжить?",
        )
        if not confirmed:
            self._set_experiment_state("MOT-EXP0", "Отменено", MUTED)
            self.status_var.set("MOT-EXP0 отменён.")
            return
        self._set_experiment_state("MOT-EXP0", "Выполняется…", GOLD)
        self._set_busy(True, "MOT-EXP0: загружаю модель и проверяю forward pass…")
        self.events.write(
            "experiment_started",
            {"experiment": "MOT-EXP0", "model_type": inspection.model_type},
        )
        threading.Thread(
            target=self._run_experiment_worker,
            args=("MOT-EXP0", inspection, "worker/validate_model.py", []),
            daemon=True,
        ).start()

    def _on_scenario_set_changed(self, _event: object | None = None) -> None:
        selected_label = self.scenario_set_combo.get()
        selected_id = next(
            (
                key for key, label in SCENARIO_SET_OPTIONS.items()
                if label == selected_label
            ),
            "balanced_v2",
        )
        self.scenario_set_var.set(selected_id)
        self.settings["scenario_set"] = selected_id
        self.settings_store.save(self.settings)
        self.status_var.set(f"Выбран набор MOT-EXP1: {selected_label}")

    def run_pilot(self) -> None:
        if self.is_busy:
            return
        inspection = self._get_model_for_experiment("MOT-EXP1")
        if inspection is None:
            return
        if not self.engine.is_ready():
            self._set_experiment_state("MOT-EXP1", "Сначала ML Engine", GOLD)
            messagebox.showwarning(
                "Нужен ML Engine",
                "Сначала подготовь ML Engine на вкладке «Обзор».",
            )
            return

        scenario_set_id = self.scenario_set_var.get()
        scenario_relative_path = SCENARIO_SET_FILES[scenario_set_id]
        scenarios = resource_path(scenario_relative_path)
        scenario_label = SCENARIO_SET_OPTIONS[scenario_set_id]
        try:
            scenario_rows = json.loads(scenarios.read_text(encoding="utf-8"))
            if not isinstance(scenario_rows, list) or not scenario_rows:
                raise ValueError("Набор сценариев пуст или имеет неверный формат.")
            scenario_count = len(scenario_rows)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            self._set_experiment_state("MOT-EXP1", "Ошибка набора", RED)
            messagebox.showerror(
                "Набор сценариев недоступен",
                f"Не удалось прочитать {scenarios.name}: {exc}",
            )
            return

        confirmed = messagebox.askyesno(
            "MOT-EXP1 · сбор активаций",
            f"Выбран набор: {scenario_label}.\n"
            f"Будет обработано {scenario_count} синтетических сценариев. "
            "Модель загрузится один раз; исходные веса не изменяются. "
            "Результаты сохранятся в новой папке и не затронут старые запуски. Запустить?",
        )
        if not confirmed:
            self._set_experiment_state("MOT-EXP1", "Отменено", MUTED)
            self.status_var.set("MOT-EXP1 отменён.")
            return

        self._set_experiment_state("MOT-EXP1", "Выполняется…", GOLD)
        self._set_busy(
            True,
            f"MOT-EXP1: собираю активации · {scenario_count} сценариев…",
        )
        self.events.write(
            "experiment_started",
            {
                "experiment": "MOT-EXP1",
                "model_type": inspection.model_type,
                "scenario_set": scenario_set_id,
                "scenario_count": scenario_count,
            },
        )
        threading.Thread(
            target=self._run_experiment_worker,
            args=(
                "MOT-EXP1",
                inspection,
                "worker/capture_activations.py",
                ["--scenarios", str(scenarios)],
                {
                    "scenario_set": scenario_set_id,
                    "scenario_file": scenarios.name,
                    "scenario_count_expected": scenario_count,
                },
            ),
            daemon=True,
        ).start()

    def _run_experiment_worker(
        self,
        experiment: str,
        inspection: ModelInspection,
        worker_relative_path: str,
        extra_arguments: list[str],
        run_details: dict[str, Any] | None = None,
    ) -> None:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output = app_data_dir() / "runs" / run_id
        output.mkdir(parents=True, exist_ok=True)
        worker = resource_path(worker_relative_path)
        run_metadata = {
            "run_id": run_id,
            "experiment": experiment,
            "started_at": datetime.now(UTC).isoformat(),
            "model_path": inspection.path,
            "model_type": inspection.model_type,
            "status": "running",
            "worker": worker_relative_path,
            **(run_details or {}),
        }
        run_file = output / "run.json"
        log_file = output / "worker.log"
        run_file.write_text(
            json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        exit_code = 1
        error: str | None = None
        try:
            if not worker.is_file():
                raise FileNotFoundError(f"Файл экспериментального worker не найден: {worker}")
            command = [
                str(self.engine.python_path),
                str(worker),
                "--model",
                inspection.path,
                "--output",
                str(output),
                *extra_arguments,
            ]
            self._post_log(f"Запуск worker {experiment}: {worker.name}")
            with log_file.open("w", encoding="utf-8") as log_stream:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    **hidden_process_options(),
                )
                assert process.stdout is not None
                for line in process.stdout:
                    clean = line.rstrip()
                    if not clean:
                        continue
                    log_stream.write(clean + "\n")
                    log_stream.flush()
                    self._handle_worker_line(clean, experiment)
                exit_code = process.wait()
            if exit_code != 0:
                error = "Worker завершился с ошибкой. Подробности находятся в worker.log."
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._post_log(f"ОШИБКА {experiment}: {error}")

        run_metadata["status"] = "completed" if exit_code == 0 else "failed"
        run_metadata["finished_at"] = datetime.now(UTC).isoformat()
        run_metadata["exit_code"] = exit_code
        if error:
            run_metadata["error"] = error
        summary_path = output / "summary.json"
        if summary_path.is_file():
            try:
                run_metadata["summary"] = json.loads(
                    summary_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                run_metadata["summary_error"] = str(exc)
        run_file.write_text(
            json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.events.write(
            "experiment_completed" if exit_code == 0 else "experiment_failed",
            {
                "experiment": experiment,
                "run_id": run_id,
                "exit_code": exit_code,
                "output_directory": str(output),
                "error": error[:1000] if error else None,
            },
        )
        self._post_ui(
            self._finish_experiment,
            experiment,
            exit_code == 0,
            str(output),
            error,
        )

    def _finish_experiment(
        self,
        experiment: str,
        success: bool,
        output: str,
        error: str | None = None,
    ) -> None:
        if success:
            self._set_experiment_state(experiment, "Успешно", MINT)
            self._set_busy(
                False,
                f"{experiment} завершён. Результаты сохранены.",
                success=True,
            )
            messagebox.showinfo(
                f"{experiment} завершён",
                f"Эксперимент успешно выполнен.\n\nРезультаты:\n{output}",
            )
        else:
            self._set_experiment_state(experiment, "Ошибка", RED)
            self._set_busy(
                False,
                f"{experiment} завершился с ошибкой.",
                success=False,
            )
            messagebox.showerror(
                f"Ошибка {experiment}",
                (error or "Worker завершился с ошибкой.")
                + f"\n\nПодробный журнал и результаты:\n{output}",
            )
        self.show_page("results")

    @staticmethod
    def _format_duration(seconds: float) -> str:
        value = max(0, int(seconds))
        hours, remainder = divmod(value, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def _set_busy(
        self, busy: bool, message: str | None = None, success: bool | None = None
    ) -> None:
        self.is_busy = busy
        if busy:
            self.operation_started_at = time.monotonic()
            self.operation_progress_started_at = None
            self.operation_progress_current = None
            self.operation_progress_total = None
            self.operation_var.set(message or "Выполняется операция…")
            self.operation_detail_var.set("Прошло 00:00")
            self.operation_status_label.configure(fg=GOLD)
            self.operation_progress.stop()
            self.operation_progress.configure(mode="indeterminate", maximum=100, value=0)
            self.operation_progress.start(12)
            self.status_var.set(message or "Выполняется операция…")
            if self.operation_after_id is not None:
                self.after_cancel(self.operation_after_id)
            self._operation_tick()
        else:
            if self.operation_after_id is not None:
                try:
                    self.after_cancel(self.operation_after_id)
                except tk.TclError:
                    pass
                self.operation_after_id = None
            self.operation_progress.stop()
            self.operation_progress.configure(mode="indeterminate", maximum=100, value=0)
            self.operation_started_at = None
            self.operation_progress_started_at = None
            self.operation_progress_current = None
            self.operation_progress_total = None
            final_message = message or "Готово к работе"
            self.operation_var.set(final_message)
            self.operation_detail_var.set("Завершено")
            self.operation_status_label.configure(
                fg=MINT if success is True else (RED if success is False else MUTED)
            )
            self.status_var.set(final_message)

    def _operation_tick(self) -> None:
        if not self.is_busy or self.operation_started_at is None:
            self.operation_after_id = None
            return
        now = time.monotonic()
        elapsed = now - self.operation_started_at
        parts = [f"Прошло {self._format_duration(elapsed)}"]
        current = self.operation_progress_current
        total = self.operation_progress_total
        if current is not None and total is not None:
            parts.append(f"{current}/{total}")
            started = self.operation_progress_started_at
            if started is not None and current >= 2 and current < total:
                average = (now - started) / max(1, current - 1)
                remaining = average * (total - current)
                parts.append(f"осталось ~{self._format_duration(remaining)}")
            elif current == 1:
                parts.append("расчёт времени…")
        self.operation_detail_var.set(" · ".join(parts))
        self.operation_after_id = self.after(1000, self._operation_tick)

    def _update_operation_stage(self, message: str, phase: str | None = None) -> None:
        self.operation_var.set(message)
        self.status_var.set(message)
        if phase in {"saving", "completed"}:
            self.operation_progress.stop()
            self.operation_progress.configure(mode="indeterminate", value=0)
            self.operation_progress.start(12)

    def _update_worker_progress(
        self, current: int, total: int, message: str
    ) -> None:
        if total <= 0:
            return
        if self.operation_progress_started_at is None:
            self.operation_progress_started_at = time.monotonic()
        self.operation_progress_current = max(0, min(current, total))
        self.operation_progress_total = total
        self.operation_var.set(message)
        self.status_var.set(message)
        self.operation_progress.stop()
        self.operation_progress.configure(
            mode="determinate", maximum=total, value=self.operation_progress_current
        )

    def _handle_worker_line(self, line: str, operation: str) -> None:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            self._post_log(line)
            return
        if not isinstance(payload, dict):
            self._post_log(line)
            return
        message = str(payload.get("message", line))
        self._post_log(message)
        phase = payload.get("phase")
        self._post_ui(
            self._update_operation_stage,
            f"{operation}: {message}",
            str(phase) if phase is not None else None,
        )
        current = payload.get("progress")
        total = payload.get("total")
        if isinstance(current, int) and isinstance(total, int) and total > 0:
            self._post_ui(
                self._update_worker_progress,
                current,
                total,
                f"{operation}: {message}",
            )

    def _append_log(self, line: str) -> None:
        self.log_lines.append(line)
        self.log_lines = self.log_lines[-500:]
        self.events.write("worker_output", {"line": line[:1000]})
        if self.page == "journal":
            self.show_page("journal")

    def _post_log(self, line: str) -> None:
        self._post_ui(self._append_log, line)

    def _post_ui(self, callback: Callable, *args) -> None:
        self.after(0, lambda: callback(*args))


def _smoke_test() -> int:
    info = collect_system_info()
    report = json.dumps({
        "application": "Experiment Workbench",
        "version": __version__,
        "platform": info.operating_system,
        "architecture": info.architecture,
        "gpu_count": len(info.gpus),
    }, ensure_ascii=False)
    # PyInstaller --windowed intentionally provides no console streams.
    output = getattr(sys, "stdout", None)
    if output is not None:
        print(report, file=output)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        raise SystemExit(_smoke_test())
    application = ExperimentWorkbench()
    application.mainloop()


if __name__ == "__main__":
    main()
