import sys
import os
import csv
import datetime
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, 
                               QTabWidget, QComboBox, QTextEdit, QFormLayout,QTableWidget, 
                               QTableWidgetItem, QHeaderView,
                               QMessageBox, QGroupBox, QScrollArea)
from PySide6.QtGui import QPixmap
from PySide6.QtCore import Qt

# --- Загрузка моделей и данных для OLAP ---
MODELS = {}
MODEL_NAMES_RU = {
    "LinearRegression": "Линейная регрессия",
    "MLP": "Нейросеть (MLP)",
    "DecisionTree": "Дерево решений",
    "RandomForest": "Случайный лес"
}

if os.path.exists("models"):
    for f in os.listdir("models"):
        if f.endswith("_latest.joblib"):
            name = f.split("_")[0]
            MODELS[MODEL_NAMES_RU.get(name, name)] = joblib.load(f"models/{f}")

# Пытаемся загрузить данные для OLAP из папки data
try:
    df_olap = pd.read_csv("data/train_clean.csv")
except FileNotFoundError:
    df_olap = None

# --- Поля ввода ---
FIELDS = [
    ("crim", "Уровень преступности", "0.1", "0 - 100"), 
    ("zn", "Доля жилой застройки (>25 соток)", "0", "0 - 100"), 
    ("indus", "Доля промышленных зон", "7.0", "0 - 30"),
    ("chas", "Дом у реки? (1 - да, 0 - нет)", "0", "0 или 1"), 
    ("nox", "Загрязнение воздуха (NOx)", "0.5", "0.3 - 0.9"), 
    ("rm", "Количество комнат", "6.2", "3 - 10"),
    ("age", "Процент старых домов (до 1940 г.)", "60", "0 - 100"), 
    ("dis", "Удаленность от центра (миль)", "4.5", "1 - 13"), 
    ("rad", "Близость к трассам (индекс)", "4", "1 - 24"),
    ("tax", "Ставка налога на недвижимость", "300", "150 - 800"), 
    ("ptratio", "Учеников на 1 учителя", "18", "12 - 25"), 
    ("black", "Доля афроамериканцев (индекс)", "390", "0 - 400"),
    ("lstat", "Процент малообеспеченных (%)", "10", "1 - 40"),
]

# --- Логирование в папку logs ---
def log_action(action):
    os.makedirs("logs", exist_ok=True) # На всякий случай
    file_exists = os.path.isfile("logs/user_logs.csv")
    with open("logs/user_logs.csv", mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        if not file_exists:
            writer.writerow(["Дата и время", "Действие"])
        writer.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), action])

class RealEstateApp(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Прогноз стоимости недвижимости (PySide6)")
        self.resize(1050, 800)
        self.setStyleSheet("""
            QMainWindow { background-color: #1e1e2e; }
            QLabel { color: #e6e6f0; font-size: 14px; }
            QTabWidget::pane { border: 1px solid #3a3a4f; }
            QTabBar::tab { background: #2a2a3c; color: #e6e6f0; padding: 10px; }
            QTabBar::tab:selected { background: #7c5cff; }
            QLineEdit { background: #2a2a3c; color: #e6e6f0; border: 1px solid #3a3a4f; padding: 4px; border-radius: 4px; }
            QPushButton { background: #7c5cff; color: white; border: none; padding: 8px 16px; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background: #9b7cff; }
            QComboBox { background: #2a2a3c; color: #e6e6f0; border: 1px solid #3a3a4f; padding: 4px; border-radius: 4px; }
            QComboBox QAbstractItemView { background: #2a2a3c; color: #e6e6f0; selection-background-color: #7c5cff; }
            QTextEdit { background: #2a2a3c; color: #e6e6f0; border: 1px solid #3a3a4f; font-family: Consolas, monospace; }
            QGroupBox { border: 1px solid #3a3a4f; margin-top: 10px; border-radius: 6px; padding-top: 15px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; color: #9a9ab0; }
            QScrollArea { border: none; background-color: #1e1e2e; }
        """)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.init_predict_tab()
        self.init_olap_tab()
        self.init_graphs_tab()
        self.init_help_tab()
        self.init_log_tab()
        
        log_action("Запуск приложения")

    def init_predict_tab(self):
        tab = QWidget()
        main_layout = QVBoxLayout(tab)

        # === Верхняя половина ===
        top_layout = QHBoxLayout()
        
        # 1. Левая колонка: Характеристики
        form_box = QGroupBox("Характеристики объекта")
        form_layout = QVBoxLayout()
        col_layout = QHBoxLayout()
        col1 = QFormLayout()
        col2 = QFormLayout()
        self.entries = {}
        
        for i, (k, label, default, rng) in enumerate(FIELDS):
            le = QLineEdit(); le.setText(default); le.setFixedWidth(70)
            # Добавляем всплывающую подсказку с диапазоном
            le.setToolTip(f"Допустимый диапазон: {rng}")
            self.entries[k] = le
            
            lbl = QLabel(label)
            lbl.setToolTip(f"Допустимый диапазон: {rng}")
            
            if i < 7: col1.addRow(lbl, le)
            else: col2.addRow(lbl, le)
            
        col_layout.addLayout(col1); col_layout.addLayout(col2)
        form_layout.addLayout(col_layout); form_box.setLayout(form_layout)
        top_layout.addWidget(form_box, 3)

        # 2. Средняя колонка: Прогноз
        right_box = QGroupBox("Прогноз")
        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Выберите модель:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(sorted(list(MODELS.keys())))
        right_layout.addWidget(self.model_combo)
        
        self.result_label = QLabel("—")
        self.result_label.setStyleSheet("font-size: 30px; color: #4ade80; font-weight: bold; margin: 10px 0;")
        self.result_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.result_label)
        
        self.btn_predict = QPushButton("Спрогнозировать")
        self.btn_predict.clicked.connect(self.make_prediction)
        right_layout.addWidget(self.btn_predict)
        right_layout.addStretch(); right_box.setLayout(right_layout)
        top_layout.addWidget(right_box, 1)

        # 3. Правая колонка: Сценарии
        scen_box = QGroupBox("Готовые сценарии")
        scen_layout = QVBoxLayout()
        scenarios = [
            ("Эконом-класс", 0), ("Средний класс", 1), ("Бизнес-класс", 2)
        ]
        for name, r_idx in scenarios:
            btn = QPushButton(name)
            btn.clicked.connect(lambda checked, r=r_idx: self.fill_scenario(r))
            scen_layout.addWidget(btn)
        scen_layout.addStretch(); scen_box.setLayout(scen_layout)
        top_layout.addWidget(scen_box, 1)

        main_layout.addLayout(top_layout, 6) 

        # === Нижняя половина ===
        table_box = QGroupBox("Исходные данные (Обучающая выборка)")
        table_layout = QVBoxLayout()
        
        self.data_table = QTableWidget()
        self.data_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.data_table.setAlternatingRowColors(True)
        self.data_table.setStyleSheet("alternate-background-color: #2a2a3c; background-color: #1e1e2e;")
        
        # Заполняем таблицу данными, если файл загружен
        if df_olap is not None:
            display_df = df_olap.head(20).copy().round(2) # Берем первые 20 строк
            
            self.data_table.setRowCount(len(display_df))
            self.data_table.setColumnCount(len(display_df.columns))
            self.data_table.setHorizontalHeaderLabels(display_df.columns)
            
            for row in range(len(display_df)):
                for col in range(len(display_df.columns)):
                    item = QTableWidgetItem(str(display_df.iloc[row, col]))
                    item.setTextAlignment(Qt.AlignCenter)
                    self.data_table.setItem(row, col, item)
            
            self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        else:
            self.data_table.setRowCount(1)
            self.data_table.setColumnCount(1)
            self.data_table.setItem(0, 0, QTableWidgetItem("Данные не найдены. Запустите Kk.py"))

        table_layout.addWidget(self.data_table)
        table_box.setLayout(table_layout)
        main_layout.addWidget(table_box, 4) 

        self.tabs.addTab(tab, "🔮 Прогноз")
    def fill_scenario(self, row):
        if row == 0: # Эконом-класс 
            values = {
                "crim": "3.5", "zn": "0", "indus": "18.0", "chas": "0", "nox": "0.6",
                "rm": "5.0", "age": "85.0", "dis": "2.5", "rad": "24", "tax": "666",
                "ptratio": "20.2", "black": "350.0", "lstat": "20.5"
            }
        elif row == 1: # Средний класс
            values = {
                "crim": "0.2", "zn": "0", "indus": "7.0", "chas": "0", "nox": "0.5",
                "rm": "6.2", "age": "60.0", "dis": "4.5", "rad": "4", "tax": "307",
                "ptratio": "18.0", "black": "390.0", "lstat": "10.0"
            }
        elif row == 2: # Бизнес-класс 
            values = {
                "crim": "0.01", "zn": "80", "indus": "2.0", "chas": "1", "nox": "0.4",
                "rm": "8.0", "age": "15.0", "dis": "7.5", "rad": "2", "tax": "200",
                "ptratio": "14.0", "black": "395.0", "lstat": "3.0"
            }
            
        for k, v in values.items():
            if k in self.entries:
                self.entries[k].setText(v)
    def init_olap_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls_layout = QHBoxLayout()
        
        self.olap_dict = {
            "chas": "Близость к реке", 
            "rad": "Доступность трасс", 
            "zn": "Жилая застройка", 
            "ptratio": "Ученик/учитель"
        }
        
        controls_layout.addWidget(QLabel("Ось X (столбцы):"))
        self.olap_x = QComboBox()
        self.olap_x.addItems(list(self.olap_dict.values())) 
        controls_layout.addWidget(self.olap_x)
        
        controls_layout.addWidget(QLabel("Ось Y (строки):"))
        self.olap_y = QComboBox()
        self.olap_y.addItems(list(self.olap_dict.values())) 
        self.olap_y.setCurrentIndex(1) # По умолчанию ставим "Доступность трасс"
        controls_layout.addWidget(self.olap_y)
        
        btn_olap = QPushButton("Построить OLAP-карту")
        btn_olap.clicked.connect(self.build_olap_table)
        controls_layout.addWidget(btn_olap)
        controls_layout.addStretch()
        layout.addLayout(controls_layout)
        
        self.olap_img_label = QLabel("Нажмите кнопку для построения OLAP-карты")
        self.olap_img_label.setAlignment(Qt.AlignCenter)
        self.olap_img_label.setStyleSheet("background-color: #2a2a3c; border: 1px solid #3a3a4f;")
        layout.addWidget(self.olap_img_label)
        self.tabs.addTab(tab, "📈 OLAP-анализ")
    def build_olap_table(self):
        if df_olap is None:
            self.olap_img_label.setText("Ошибка: Файл data/train_clean.csv не найден.\nЗапустите Kk.py")
            return
        reverse_dict = {v: k for k, v in self.olap_dict.items()}
        feat_x = reverse_dict.get(self.olap_x.currentText(), "chas")
        feat_y = reverse_dict.get(self.olap_y.currentText(), "rad")
        try:
            pivot = df_olap.pivot_table(values="medv", index=feat_y, columns=feat_x, aggfunc="mean")
            plt.figure(figsize=(11, 6))
            
            sns.heatmap(
                pivot, 
                annot=True, 
                fmt=".1f",            
                cmap="YlGnBu",   
                linewidths=1,   
                linecolor='white',
                annot_kws={
                    "size": 8, 
                    "color": "black",       
                    "weight": "bold"        
                }, 
                cbar_kws={'label': 'Средняя цена (тыс. $)'}
            )
            title_x = self.olap_x.currentText()
            title_y = self.olap_y.currentText()
            plt.title(f"OLAP: Средняя цена (medv) по {title_x} и {title_y}", fontsize=12, pad=15)
            plt.xlabel(title_x) # Подпись оси X на русском
            plt.ylabel(title_y) # Подпись оси Y на русском
            plt.xticks(rotation=45, ha='right')  
            plt.tight_layout()
            
            temp_file = "logs/temp_olap.png" 
            plt.savefig(temp_file, dpi=150) 
            plt.close()
            
            pixmap = QPixmap(temp_file)
            pixmap = pixmap.scaledToWidth(950, Qt.SmoothTransformation)
            self.olap_img_label.setPixmap(pixmap)
            
            log_action(f"Построена OLAP-карта: {feat_x} x {feat_y}")
            self.update_logs_display()
        except Exception as e:
            self.olap_img_label.setText(f"Ошибка при построении: {e}")

    def init_graphs_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel("Выберите модель для графика важности:"))
        self.imp_combo = QComboBox()
        self.imp_combo.addItems(list(MODELS.keys()))
        self.imp_combo.currentTextChanged.connect(self.update_importance_graph)
        top_layout.addWidget(self.imp_combo)
        top_layout.addStretch()
        layout.addLayout(top_layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        
        graphs = [
            ("graphs/corr_matrix.png", "Корреляционная матрица признаков"),
            ("graphs/medv_dist.png", "Распределение стоимости (medv)"),
            ("graphs/scatter_key.png", "Зависимость цены от числа комнат и статуса")
        ]
        
        for filename, title in graphs:
            if os.path.exists(filename):
                lbl_title = QLabel(title)
                lbl_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #7c5cff; margin-top: 15px;")
                content_layout.addWidget(lbl_title)
                lbl_img = QLabel()
                pixmap = QPixmap(filename)
                pixmap = pixmap.scaledToWidth(800, Qt.SmoothTransformation)
                lbl_img.setPixmap(pixmap)
                lbl_img.setAlignment(Qt.AlignCenter)
                content_layout.addWidget(lbl_img)
            else:
                lbl_missing = QLabel(f"Файл {filename} не найден. Запустите Kk.py.")
                lbl_missing.setStyleSheet("color: #f87171;")
                content_layout.addWidget(lbl_missing)

        self.imp_title = QLabel("Важность признаков")
        self.imp_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #7c5cff; margin-top: 15px;")
        content_layout.addWidget(self.imp_title)
        
        self.imp_img = QLabel()
        self.imp_img.setAlignment(Qt.AlignCenter)
        content_layout.addWidget(self.imp_img)
        
        self.update_importance_graph() 

        content_layout.addStretch()
        scroll.setWidget(content_widget)
        layout.addWidget(scroll)
        self.tabs.addTab(tab, "📊 Графики")
        
    def update_importance_graph(self):
        selected_model = self.imp_combo.currentText()
        orig_name = None
        for eng, ru in MODEL_NAMES_RU.items():
            if ru == selected_model:
                orig_name = eng
                break
        
        if orig_name:
            img_path = f"graphs/importance_{orig_name}.png"
            if os.path.exists(img_path):
                pixmap = QPixmap(img_path)
                pixmap = pixmap.scaledToWidth(800, Qt.SmoothTransformation)
                self.imp_img.setPixmap(pixmap)
                self.imp_title.setText(f"Важность признаков: {selected_model}")
            else:
                self.imp_img.setText(f"Для модели {selected_model} график не предусмотрен.")
    def init_help_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        text = QTextEdit()
        text.setReadOnly(True)
        # Увеличен базовый шрифт до 16px, заголовки адаптированы пропорционально
        text.setStyleSheet("QTextEdit { font-size: 16px; line-height: 150%; padding: 10px; }")

        try:
            df_metrics = pd.read_csv("data/model_metrics.csv")
            metrics_html = "<h2 style='color:#e6e6f0; font-size: 22px; margin-top: 25px; border-bottom: 1px solid #3a3a4f;'>Результаты метрик моделей</h2>"
            metrics_html += "<table border='1' cellpadding='8' style='border-collapse: collapse; color: #e6e6f0; text-align: center; width: 100%;'>"
            metrics_html += "<tr style='background-color: #3a3a4f;'><th>Модель</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>"
            for _, row in df_metrics.iterrows():
                model_ru = row['model']
                for eng, ru in MODEL_NAMES_RU.items():
                    if eng in model_ru: model_ru = ru; break
                metrics_html += f"<tr><td>{model_ru}</td><td>{row['MAE']:.3f}</td><td>{row['RMSE']:.3f}</td><td>{row['R2']:.3f}</td></tr>"
            metrics_html += "</table>"
        except Exception:
            metrics_html = "<p style='color:#f87171;'>Файл с метриками не найден. Запустите Kk.py</p>"  
        html_content = f"""
            {metrics_html}
            <h1 style='color:#7c5cff; font-size: 28px; margin-bottom: 10px;'>О программе</h1>
            <p style='font-size: 16px;'>
                Приложение разработано для прогнозирования средней стоимости домов 
                (Boston Housing Dataset) с использованием алгоритмов машинного обучения. 
                Система поддерживает как локальный анализ через Desktop-интерфейс, 
                так и удаленный доступ через Telegram-бота.
            </p>
            
            <h2 style='color:#e6e6f0; font-size: 22px; margin-top: 25px; border-bottom: 1px solid #3a3a4f; padding-bottom: 5px;'>Доступные модели</h2>
            <ul style='font-size: 16px; line-height: 160%;'>
                <li style='margin-bottom: 12px;'>
                    <b style='color:#9b7cff;'>Линейная регрессия (Ridge)</b><br>
                    Гребневая регрессия с L2-регуляризацией. Добавляет штраф за большие веса коэффициентов, 
                    что предотвращает переобучение при мультиколлинеарности признаков. 
                    Отличается высокой интерпретируемостью и стабильностью на небольших выборках.
                </li>
                <li style='margin-bottom: 12px;'>
                    <b style='color:#9b7cff;'>Нейросеть (MLP)</b><br>
                    Многослойный перцептрон с архитектурой (64, 32). Способен выявлять сложные нелинейные зависимости 
                    между признаками. Использует Adam-оптимизатор и раннюю остановку для предотвращения переобучения. 
                    Требует предварительной стандартизации данных.
                </li>
                <li style='margin-bottom: 12px;'>
                    <b style='color:#9b7cff;'>Дерево решений</b><br>
                    Иерархическая модель, разбивающая пространство признаков на прямоугольные области. 
                    Не требует масштабирования данных, устойчив к выбросам и легко визуализируется. 
                    Может переобучаться без ограничения глубины или минимального числа листьев.
                </li>
                <li style='margin-bottom: 12px;'>
                    <b style='color:#9b7cff;'>Случайный лес (Random Forest)</b><br>
                    Ансамбль из 300 деревьев решений, обучаемых на бутстрэп-выборках со случайным подмножеством признаков. 
                    Усреднение предсказаний снижает дисперсию и повышает обобщающую способность. 
                    Обычно демонстрирует лучшую точность среди базовых алгоритмов на данном датасете.
                </li>
            </ul>
                        <h2 style='color:#e6e6f0; font-size: 22px; margin-top: 25px; border-bottom: 1px solid #3a3a4f; padding-bottom: 5px;'>Готовые сценарии (эталонные объекты)</h2>
            <p style='font-size: 16px;'>Кнопки быстрого заполнения на вкладке «Прогноз» подставляют следующие значения:</p>
            
            <ul style='font-size: 16px; line-height: 160%;'>
                <li style='margin-bottom: 12px;'>
                    <b style='color:#9b7cff;'>🏠 Эконом-класс</b><br>
                    <i>Маленький дом в неблагополучном районе.</i><br>
                    • Преступность: 3.5 (высокая)<br>
                    • Комнат: 5.0<br>
                    • Возраст дома: 85% (очень старый)<br>
                    • Налог: 666 (высокий)<br>
                    • Экология (NOx): 0.6 (плохая)<br>
                    • Социальный статус (lstat): 20.5% (низкий)
                </li>
                
                <li style='margin-bottom: 12px;'>
                    <b style='color:#9b7cff;'>🏡 Средний класс</b><br>
                    <i>Типичный дом в спальном районе.</i><br>
                    • Преступность: 0.2 (низкая)<br>
                    • Комнат: 6.2<br>
                    • Возраст дома: 60%<br>
                    • Налог: 307 (средний)<br>
                    • Экология (NOx): 0.5 (нормальная)<br>
                    • Социальный статус (lstat): 10.0% (средний)
                </li>
                
                <li style='margin-bottom: 12px;'>
                    <b style='color:#9b7cff;'>🏰 Бизнес-класс</b><br>
                    <i>Большой новый дом в престижном районе у реки.</i><br>
                    • Преступность: 0.01 (почти нет)<br>
                    • Комнат: 8.0<br>
                    • Возраст дома: 15% (новый)<br>
                    • Налог: 200 (низкий)<br>
                    • Экология (NOx): 0.4 (хорошая)<br>
                    • У реки: Да (chas = 1)<br>
                    • Социальный статус (lstat): 3.0% (высокий)
                </li>
            </ul>
            <h2 style='color:#e6e6f0; font-size: 22px; margin-top: 25px; border-bottom: 1px solid #3a3a4f; padding-bottom: 5px;'>Функциональные возможности</h2>
            <ul style='font-size: 16px; line-height: 160%;'>
                <li style='margin-bottom: 8px;'>🔮 <b>Прогнозирование:</b> Ввод характеристик объекта и получение оценки стоимости.</li>
                <li style='margin-bottom: 8px;'>📈 <b>OLAP-анализ:</b> Построение тепловых карт средних цен по двум признакам.</li>
                <li style='margin-bottom: 8px;'>📊 <b>EDA-графики:</b> Корреляционная матрица, распределение цен, важность признаков.</li>
                <li style='margin-bottom: 8px;'>📝 <b>Журналирование:</b> Автоматическая запись всех действий пользователя в CSV-лог.</li>
            </ul>
        """
        
        text.setHtml(html_content)
        layout.addWidget(text)
        self.tabs.addTab(tab, "📖 Справка")

    def init_log_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        layout.addWidget(self.log_text)
        self.update_logs_display()
        self.tabs.addTab(tab, "📝 Журнал действий")

    def make_prediction(self):
        selected_model_ru = self.model_combo.currentText()
        if not selected_model_ru: return

        # Словарь с допустимыми диапазонами для каждого признака: (мин, макс)
        LIMITS = {
            "crim": (0, 100), "zn": (0, 100), "indus": (0, 30), "chas": (0, 1),
            "nox": (0.3, 0.9), "rm": (3, 10), "age": (0, 100), "dis": (1, 13),
            "rad": (1, 24), "tax": (150, 800), "ptratio": (12, 25), 
            "black": (0, 400), "lstat": (1, 40)
        }

        try:
            row = []
            for k, label, default, rng in FIELDS:
                val = self.entries[k].text().strip().replace(",", ".")
                
                # 1. Проверка на пустоту
                if not val:
                    QMessageBox.warning(self, "Ошибка", f"Поле «{label}» не может быть пустым!")
                    return
                
                # 2. Проверка, что это число
                num = float(val)
                
                # 3. Проверка диапазона
                min_val, max_val = LIMITS.get(k, (-float('inf'), float('inf')))
                if not (min_val <= num <= max_val):
                    QMessageBox.warning(self, "Ошибка", f"Поле «{label}» должно быть от {min_val} до {max_val}.\nВы ввели: {num}")
                    return
                    
                row.append(num)

        except ValueError:
            QMessageBox.critical(self, "Ошибка", "Все поля должны содержать числовые значения!")
            return

        try:
            pred = MODELS[selected_model_ru].predict(np.array([row]))[0]
            self.result_label.setText(f"${pred * 1000:,.0f}")
            log_action(f"Прогноз ({selected_model_ru}): {pred:.2f} тыс. $")
            self.update_logs_display()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка модели: {e}")

    def update_logs_display(self):
        # ПУТЬ К ЛОГАМ ИЗМЕНЕН НА logs/
        if os.path.exists("logs/user_logs.csv"):
            with open("logs/user_logs.csv", "r", encoding="utf-8") as f:
                self.log_text.setText(f.read())

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RealEstateApp()
    window.show()
    sys.exit(app.exec())