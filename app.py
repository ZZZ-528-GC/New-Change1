import os
import sys
import sqlite3
import cv2
import numpy as np
from datetime import datetime
os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'] = '1'
os.environ['QT_SCREEN_SCALE_FACTORS'] = '1'
os.environ['QT_ENABLE_HIGHDPI_SCALING'] = '1'
from PyQt6.QtCore import QTimer, Qt, QPropertyAnimation, QEasingCurve
from PyQt6.QtGui import QAction, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QGridLayout,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSplitter,
    QSplashScreen,
    QStatusBar,
    QSizePolicy,
    QTextEdit,
    QInputDialog,
    QTableView,
    QVBoxLayout,
    QWidget,
    QMessageBox,
)
from PyQt6.QtGui import QStandardItemModel, QStandardItem

CAMERA_IDS = [0, 1, 2]

class MachineVisionWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Machine Vision UI - PyQt")
        self.resize(1400, 900)

        self.captures = []
        self.video_labels = []
        self.process_labels = []
        self.is_running = False
        self.heartbeat = False
        self.recording = False
        self.recorders = []
        self.process_mode = "overlay"  # raw / gray / edges / overlay
        self.frame_count = 0
        self.last_fps = 0

        self.current_user = None
        self.user_role = "guest"  # guest / operator / admin

        self.setup_database()
        self.setup_cameras()
        self.setup_ui()
        self.setup_menu()
        self.set_role("guest")
        self.setup_timers()

    def setup_database(self):
        self.db_conn = sqlite3.connect("detection_results.db")
        self.db_cursor = self.db_conn.cursor()
        self.db_cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                battery_id TEXT,
                thickness REAL,
                short_circuit TEXT,
                a1 REAL,
                a2 REAL,
                a3 REAL,
                a1_a2_dist REAL,
                a1_a3_dist REAL,
                mode TEXT
            )
            """
        )
        self.db_cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                role TEXT NOT NULL
            )
            """
        )
        self.db_conn.commit()

        # 初始化默认账户
        self.db_cursor.execute("INSERT OR IGNORE INTO users (username, password, role) VALUES (?, ?, ?)", ("admin", "admin123", "admin"))
        self.db_cursor.execute("INSERT OR IGNORE INTO users (username, password, role) VALUES (?, ?, ?)", ("operator", "op123", "operator"))
        self.db_conn.commit()

    def setup_cameras(self):
        for cam_id in CAMERA_IDS:
            cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
            self.captures.append(cap)

    def setup_ui(self):
        container = QWidget()
        self.setCentralWidget(container)

        main_layout = QHBoxLayout(container)

        video_widget = QWidget()
        video_layout = QVBoxLayout(video_widget)

        grid_layout = QGridLayout()
        grid_layout.setSpacing(10)

        for i, cam_id in enumerate(CAMERA_IDS):
            raw_label = QLabel(f"Camera {cam_id} - 原始")
            raw_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            raw_label.setStyleSheet("border:2px solid #444; border-radius: 8px; background:#141414; color:#EEE; font-size: 14px; font-weight: 600;")
            raw_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            proc_label = QLabel(f"Camera {cam_id} - 处理")
            proc_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            proc_label.setStyleSheet("border:2px solid #444; border-radius: 8px; background:#141414; color:#EEE; font-size: 14px; font-weight: 600;")
            proc_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            self.video_labels.append(raw_label)
            self.process_labels.append(proc_label)

            row = i // 3
            col = i % 3
            grid_layout.addWidget(raw_label, row*2, col)
            grid_layout.addWidget(proc_label, row*2 + 1, col)

        video_layout.addLayout(grid_layout)

        main_layout.addWidget(video_widget, stretch=4)

        right_splitter = QSplitter(Qt.Orientation.Vertical)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setPlaceholderText("日志输出在这里...")

        # 数据表格显示区
        self.table_view = QTableView()
        self.table_model = QStandardItemModel()
        self.table_model.setHorizontalHeaderLabels([
            "ID", "时间", "电池ID", "厚度", "短路", "A1", "A2", "A3", "A1->A2", "A1->A3", "模式"
        ])
        self.table_view.setModel(self.table_model)

        self.refresh_table_button = QPushButton("刷新记录")
        self.refresh_table_button.clicked.connect(self.load_db_data)
        self.export_csv_button = QPushButton("导出CSV")
        self.export_csv_button.clicked.connect(self.export_csv)

        controls_widget = QWidget()
        controls_layout = QVBoxLayout(controls_widget)

        self.start_button = QPushButton("开始")
        self.start_button.clicked.connect(self.toggle_start)

        self.record_button = QPushButton("开始录像")
        self.record_button.clicked.connect(self.toggle_record)

        self.snapshot_button = QPushButton("截图")
        self.snapshot_button.clicked.connect(self.take_snapshot)

        self.battery_id_edit = QLineEdit()
        self.battery_id_edit.setPlaceholderText("电池ID")
        self.thickness_edit = QLineEdit()
        self.thickness_edit.setPlaceholderText("电池厚度 (mm)")

        self.short_circuit_combo = QComboBox()
        self.short_circuit_combo.addItems(["未知", "是", "否"])

        self.a1_edit = QLineEdit(); self.a1_edit.setPlaceholderText("A1 长度")
        self.a2_edit = QLineEdit(); self.a2_edit.setPlaceholderText("A2 长度")
        self.a3_edit = QLineEdit(); self.a3_edit.setPlaceholderText("A3 长度")
        self.a1_a2_dist_edit = QLineEdit(); self.a1_a2_dist_edit.setPlaceholderText("A1 到 A2 距离")
        self.a1_a3_dist_edit = QLineEdit(); self.a1_a3_dist_edit.setPlaceholderText("A1 到 A3 距离")

        self.save_button = QPushButton("保存检测结果")
        self.save_button.clicked.connect(self.save_to_db)

        self.auto_measure_button = QPushButton("自动视觉测量")
        self.auto_measure_button.clicked.connect(self.auto_measure_current)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["overlay", "raw", "gray", "edges"])
        self.mode_combo.currentTextChanged.connect(self.change_mode)

        self.fps_label = QLabel("FPS: 0")

        self.heartbeat_label = QLabel("心跳: OFF")
        self.heartbeat_label.setStyleSheet("color: red; font-weight: bold")

        controls_layout.addWidget(self.start_button)
        controls_layout.addWidget(self.record_button)
        controls_layout.addWidget(self.snapshot_button)

        controls_layout.addWidget(QLabel("电池ID:"))
        controls_layout.addWidget(self.battery_id_edit)
        controls_layout.addWidget(QLabel("厚度 (mm):"))
        controls_layout.addWidget(self.thickness_edit)
        controls_layout.addWidget(QLabel("短路:"))
        controls_layout.addWidget(self.short_circuit_combo)
        controls_layout.addWidget(QLabel("A1 长度:"))
        controls_layout.addWidget(self.a1_edit)
        controls_layout.addWidget(QLabel("A2 长度:"))
        controls_layout.addWidget(self.a2_edit)
        controls_layout.addWidget(QLabel("A3 长度:"))
        controls_layout.addWidget(self.a3_edit)
        controls_layout.addWidget(QLabel("A1->A2:"))
        controls_layout.addWidget(self.a1_a2_dist_edit)
        controls_layout.addWidget(QLabel("A1->A3:"))
        controls_layout.addWidget(self.a1_a3_dist_edit)
        controls_layout.addWidget(self.save_button)
        controls_layout.addWidget(self.auto_measure_button)

        controls_layout.addWidget(QLabel("显示模式:"))
        controls_layout.addWidget(self.mode_combo)
        controls_layout.addWidget(self.fps_label)
        controls_layout.addWidget(self.heartbeat_label)
        controls_layout.addStretch(1)

        right_splitter.addWidget(self.log_text)

        table_container = QWidget()
        table_layout = QVBoxLayout(table_container)
        table_tools_layout = QHBoxLayout()
        table_tools_layout.addWidget(self.refresh_table_button)
        table_tools_layout.addWidget(self.export_csv_button)
        table_layout.addLayout(table_tools_layout)
        table_layout.addWidget(self.table_view)

        right_splitter.addWidget(table_container)
        right_splitter.addWidget(controls_widget)
        right_splitter.setSizes([300, 300, 300])

        main_layout.addWidget(right_splitter, stretch=1)

        self.load_db_data()

        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("准备就绪")

    def setup_menu(self):
        menu_bar = self.menuBar()

        account_menu = menu_bar.addMenu("账户")
        self.login_action = QAction("登录", self)
        self.login_action.triggered.connect(self.login)
        account_menu.addAction(self.login_action)

        self.logout_action = QAction("登出", self)
        self.logout_action.setEnabled(False)
        self.logout_action.triggered.connect(self.logout)
        account_menu.addAction(self.logout_action)

        file_menu = menu_bar.addMenu("文件")
        exit_action = QAction("退出", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        tools_menu = menu_bar.addMenu("操作")
        clear_log_action = QAction("清空日志", self)
        clear_log_action.triggered.connect(self.log_text.clear)
        tools_menu.addAction(clear_log_action)

        self.debug_action = QAction("调试页面", self)
        self.debug_action.setEnabled(False)
        self.debug_action.triggered.connect(self.open_debug_page)
        tools_menu.addAction(self.debug_action)

        self.manage_users_action = QAction("管理账户", self)
        self.manage_users_action.setEnabled(False)
        self.manage_users_action.triggered.connect(self.manage_accounts)
        tools_menu.addAction(self.manage_users_action)

    def setup_timers(self):
        self.video_timer = QTimer(self)
        self.video_timer.timeout.connect(self.update_frames)
        self.video_timer.setInterval(30)

        self.heartbeat_timer = QTimer(self)
        self.heartbeat_timer.timeout.connect(self.update_heartbeat)
        self.heartbeat_timer.setInterval(1000)

        self.fps_timer = QTimer(self)
        self.fps_timer.timeout.connect(self.update_fps)
        self.fps_timer.setInterval(1000)

    def toggle_start(self):
        if not self.require_role("operator"):
            return
        self.click_animation(self.start_button)
        if self.is_running:
            self.video_timer.stop()
            self.heartbeat_timer.stop()
            self.fps_timer.stop()
            self.is_running = False
            self.start_button.setText("开始")
            self.statusBar.showMessage("已停止")
            self.log("停止捕获")
            self.heartbeat_label.setText("心跳: OFF")
            self.heartbeat_label.setStyleSheet("color: red; font-weight: bold")
        else:
            valid = True
            for i, cap in enumerate(self.captures):
                if not cap.isOpened():
                    self.log(f"Camera {CAMERA_IDS[i]} 未能打开")
                    valid = False
            if not valid:
                QMessageBox.warning(self, "摄像头错误", "某些摄像头无法打开，请检查连接和索引")
                return

            self.video_timer.start()
            self.heartbeat_timer.start()
            self.fps_timer.start()
            self.is_running = True
            self.start_button.setText("停止")
            self.statusBar.showMessage("运行中")
            self.log("开始捕获")

    def update_frames(self):
        for i, cap in enumerate(self.captures):
            ret, frame = cap.read()
            if not ret or frame is None:
                self.log(f"Camera {CAMERA_IDS[i]} 读取失败")
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            processed_frame = self.process_frame(frame)

            self.video_labels[i].setPixmap(self.cv_img_to_qpixmap(frame_rgb))
            self.process_labels[i].setPixmap(self.cv_img_to_qpixmap(processed_frame))

            if i == 0 and self.frame_count % 30 == 0:
                meas = self.auto_measure_frame(frame)
                if meas is not None:
                    a1, a2, a3, a1_a2, a1_a3 = meas
                    self.a1_edit.setText(f"{a1:.2f}")
                    self.a2_edit.setText(f"{a2:.2f}")
                    self.a3_edit.setText(f"{a3:.2f}")
                    self.a1_a2_dist_edit.setText(f"{a1_a2:.2f}")
                    self.a1_a3_dist_edit.setText(f"{a1_a3:.2f}")

            if self.recording and i < len(self.recorders):
                try:
                    self.recorders[i].write(cv2.resize(frame, (640, 480)))
                except Exception as e:
                    self.log(f"录像写入失败 {e}")

        self.frame_count += 1

    def process_frame(self, frame):
        if self.process_mode == "raw":
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.process_mode == "gray":
            gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            return cv2.cvtColor(gray_bgr, cv2.COLOR_BGR2RGB)

        edges = cv2.Canny(gray, 50, 150)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        if self.process_mode == "edges":
            return cv2.cvtColor(edges_bgr, cv2.COLOR_BGR2RGB)

        # overlay mode
        overlay = cv2.addWeighted(frame, 0.6, edges_bgr, 0.4, 0)
        return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    def cv_img_to_qpixmap(self, img):
        h, w, ch = img.shape
        bytes_per_line = ch * w
        qt_img = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qt_img).scaled(420, 240, Qt.AspectRatioMode.KeepAspectRatio)

    def update_heartbeat(self):
        self.heartbeat = not self.heartbeat
        status = "ON" if self.heartbeat else "OFF"
        color = "green" if self.heartbeat else "red"
        self.heartbeat_label.setText(f"心跳: {status}")
        self.heartbeat_label.setStyleSheet(f"color: {color}; font-weight: bold")

    def update_fps(self):
        self.last_fps = self.frame_count
        self.fps_label.setText(f"FPS: {self.last_fps}")
        self.frame_count = 0

    def change_mode(self, mode):
        self.process_mode = mode
        self.log(f"处理模式 => {mode}")

    def toggle_record(self):
        if not self.require_role("operator"):
            return
        self.click_animation(self.record_button)
        if not self.is_running:
            QMessageBox.warning(self, "先启动", "请先点击开始再进行录像")
            return

        self.recording = not self.recording
        if self.recording:
            self.record_button.setText("停止录像")
            self.log("开始录像")
            self.recorders = []
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            width, height = 640, 480
            for cam_id in CAMERA_IDS:
                out = cv2.VideoWriter(f"camera_{cam_id}.mp4", fourcc, 20.0, (width, height))
                self.recorders.append(out)
        else:
            self.record_button.setText("开始录像")
            for out in self.recorders:
                out.release()
            self.recorders = []
            self.log("录像已保存（camera_*.mp4）")

    def take_snapshot(self):
        if not self.require_role("operator"):
            return
        self.click_animation(self.snapshot_button)
        for i, cap in enumerate(self.captures):
            ret, frame = cap.read()
            if not ret:
                continue
            cv2.imwrite(f"snapshot_cam_{CAMERA_IDS[i]}_{int(cv2.getTickCount())}.png", frame)
        self.log("已保存快照（snapshot_cam_*.png）")

    def save_to_db(self):
        """
        将检测结果保存到数据库的方法
        包含输入验证、数据解析和数据库操作
        """
        # 检查用户是否有操作员权限
        if not self.require_role("operator"):
            return
        # 获取并验证电池ID
        battery_id = self.battery_id_edit.text().strip()
        if not battery_id:
            QMessageBox.warning(self, "输入错误", "电池ID不能为空")
            return

        # 定义一个辅助函数，用于解析浮点数输入
        def parse_float(edit, field_name):
            text = edit.text().strip()
            if not text:
                return None
            try:
                return float(text)
            except ValueError:
                raise ValueError(f"{field_name} 不是有效数字")

        try:
            thickness = parse_float(self.thickness_edit, "厚度")
            a1 = parse_float(self.a1_edit, "A1 长度")
            a2 = parse_float(self.a2_edit, "A2 长度")
            a3 = parse_float(self.a3_edit, "A3 长度")
            a1_a2 = parse_float(self.a1_a2_dist_edit, "A1->A2")
            a1_a3 = parse_float(self.a1_a3_dist_edit, "A1->A3")
        except ValueError as e:
            QMessageBox.warning(self, "输入错误", str(e))
            return

        short_circuit = self.short_circuit_combo.currentText()

        try:
            self.db_cursor.execute(
                "INSERT INTO detections (timestamp, battery_id, thickness, short_circuit, a1, a2, a3, a1_a2_dist, a1_a3_dist, mode) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now().isoformat(),
                    battery_id,
                    thickness,
                    short_circuit,
                    a1,
                    a2,
                    a3,
                    a1_a2,
                    a1_a3,
                    self.process_mode,
                ),
            )
            self.db_conn.commit()
            self.log(f"保存成功: 电池ID={battery_id}, 模式={self.process_mode}")
            QMessageBox.information(self, "保存成功", "检测结果已写入数据库。")
        except Exception as e:
            self.log(f"数据库保存失败: {e}")
            QMessageBox.critical(self, "数据库错误", f"保存失败: {e}")

    def auto_measure_frame(self, frame):
        if frame is None:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        main_cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(main_cnt)

        # 这里以像素值 / 10 作为示意的毫米换算（请依实际标定调整）
        a1 = w / 10.0
        a2 = h / 10.0
        a3 = np.sqrt(w * w + h * h) / 10.0
        a1_a2 = abs(a1 - a2)
        a1_a3 = abs(a1 - a3)

        return a1, a2, a3, a1_a2, a1_a3

    def auto_measure_current(self):
        if not self.require_role("operator"):
            return

        if not self.captures:
            QMessageBox.warning(self, "无摄像头", "未检测到摄像头")
            return

        ret, frame = self.captures[0].read()
        if not ret or frame is None:
            QMessageBox.warning(self, "读取失败", "无法从摄像头读取帧")
            return

        result = self.auto_measure_frame(frame)
        if result is None:
            QMessageBox.warning(self, "测量失败", "未检测到可测量区域")
            return

        a1, a2, a3, a1_a2, a1_a3 = result
        self.a1_edit.setText(f"{a1:.2f}")
        self.a2_edit.setText(f"{a2:.2f}")
        self.a3_edit.setText(f"{a3:.2f}")
        self.a1_a2_dist_edit.setText(f"{a1_a2:.2f}")
        self.a1_a3_dist_edit.setText(f"{a1_a3:.2f}")
        self.log("自动视觉测量完成，已填入字段")

    def require_role(self, min_role):
        role_rank = {"guest": 0, "operator": 1, "admin": 2}
        if role_rank.get(self.user_role, 0) < role_rank.get(min_role, 0):
            QMessageBox.warning(self, "权限不足", "当前账户权限不足，无法执行该操作。")
            return False
        return True

    def add_user(self, username, password, role):
        try:
            self.db_cursor.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", (username, password, role))
            self.db_conn.commit()
            self.log(f"新增用户：{username} ({role})")
            return True
        except sqlite3.IntegrityError:
            QMessageBox.warning(self, "用户已存在", "用户名已存在，请使用其它用户名")
            return False

    def delete_user(self, username):
        if username == "admin":
            QMessageBox.warning(self, "禁止操作", "不能删除管理员账户")
            return False
        self.db_cursor.execute("DELETE FROM users WHERE username = ?", (username,))
        self.db_conn.commit()
        self.log(f"已删除用户：{username}")
        return True

    def update_user_role(self, username, role):
        self.db_cursor.execute("UPDATE users SET role = ? WHERE username = ?", (role, username))
        self.db_conn.commit()
        self.log(f"用户 {username} 角色更新为 {role}")

    def authenticate(self, username, password):
        self.db_cursor.execute("SELECT role FROM users WHERE username = ? AND password = ?", (username, password))
        row = self.db_cursor.fetchone()
        return row[0] if row else None

    def list_users(self):
        self.db_cursor.execute("SELECT username, role FROM users ORDER BY role DESC, username ASC")
        return self.db_cursor.fetchall()

    def set_role(self, role, username=None):
        self.user_role = role
        self.current_user = username

        is_operator = role in ("operator", "admin")
        is_admin = role == "admin"

        self.start_button.setEnabled(is_operator)
        self.record_button.setEnabled(is_operator)
        self.snapshot_button.setEnabled(is_operator)
        self.save_button.setEnabled(is_operator)
        self.auto_measure_button.setEnabled(is_operator)
        self.refresh_table_button.setEnabled(is_operator)
        self.export_csv_button.setEnabled(is_operator)

        if hasattr(self, "debug_action"):
            self.debug_action.setEnabled(is_admin)

        if hasattr(self, "manage_users_action"):
            self.manage_users_action.setEnabled(is_admin)
        self.statusBar.showMessage(f"用户: {username or '未登录'} | 角色: {role}")

    def login(self):
        username, ok = QInputDialog.getText(self, "登录", "用户名:")
        if not ok or not username:
            return

        password, ok = QInputDialog.getText(self, "登录", "密码:", echo=QInputDialog.EchoMode.Password)
        if not ok or not password:
            return

        role = self.authenticate(username, password)
        if role:
            self.set_role(role, username)
            self.login_action.setEnabled(False)
            self.logout_action.setEnabled(True)
            QMessageBox.information(self, "登录成功", f"{role} 登录成功")
        else:
            QMessageBox.warning(self, "登录失败", "用户名或密码错误")

    def logout(self):
        self.set_role("guest", None)
        self.login_action.setEnabled(True)
        self.logout_action.setEnabled(False)
        QMessageBox.information(self, "已登出", "已退出登录，切换到访客模式")

    def open_debug_page(self):
        if not self.require_role("admin"):
            return
        QMessageBox.information(self, "调试页面", "管理员调试页面（这里可以扩展为真正调试界面）")

    def manage_accounts(self):
        if not self.require_role("admin"):
            return

        action, ok = QInputDialog.getItem(self, "账户管理", "操作:", ["新增用户", "删除用户", "修改权限", "查看用户"], 0, False)
        if not ok or not action:
            return

        if action == "新增用户":
            username, ok = QInputDialog.getText(self, "新增用户", "用户名:")
            if not ok or not username:
                return
            password, ok = QInputDialog.getText(self, "新增用户", "密码:", echo=QInputDialog.EchoMode.Password)
            if not ok or not password:
                return
            role, ok = QInputDialog.getItem(self, "新增用户", "角色:", ["operator", "admin"], 0, False)
            if not ok or not role:
                return
            self.add_user(username, password, role)

        elif action == "删除用户":
            users = [u for u, r in self.list_users() if u != "admin"]
            if not users:
                QMessageBox.information(self, "删除用户", "无可删除用户")
                return
            target, ok = QInputDialog.getItem(self, "删除用户", "选择用户:", users, 0, False)
            if not ok or not target:
                return
            self.delete_user(target)

        elif action == "修改权限":
            users = [u for u, r in self.list_users() if u != "admin"]
            if not users:
                QMessageBox.information(self, "修改权限", "无可修改用户")
                return
            target, ok = QInputDialog.getItem(self, "修改权限", "选择用户:", users, 0, False)
            if not ok or not target:
                return
            role, ok = QInputDialog.getItem(self, "修改权限", "新角色:", ["operator", "admin"], 0, False)
            if not ok or not role:
                return
            self.update_user_role(target, role)

        else:
            users = self.list_users()
            self.log("用户列表:")
            for username, role in users:
                self.log(f" - {username}: {role}")

    def load_db_data(self):
        self.table_model.removeRows(0, self.table_model.rowCount())
        try:
            self.db_cursor.execute("SELECT id, timestamp, battery_id, thickness, short_circuit, a1, a2, a3, a1_a2_dist, a1_a3_dist, mode FROM detections ORDER BY id DESC")
            rows = self.db_cursor.fetchall()
            for row in rows:
                items = [QStandardItem(str(col) if col is not None else "") for col in row]
                self.table_model.appendRow(items)
            self.log(f"已加载 {len(rows)} 条历史记录")
        except Exception as e:
            self.log(f"加载数据库失败: {e}")

    def export_csv(self):
        import csv
        try:
            with open("detection_results_export.csv", "w", newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["ID", "时间", "电池ID", "厚度", "短路", "A1", "A2", "A3", "A1->A2", "A1->A3", "模式"])
                self.db_cursor.execute("SELECT id, timestamp, battery_id, thickness, short_circuit, a1, a2, a3, a1_a2_dist, a1_a3_dist, mode FROM detections ORDER BY id DESC")
                for row in self.db_cursor.fetchall():
                    writer.writerow(row)
            self.log("已导出 detection_results_export.csv")
            QMessageBox.information(self, "导出成功", "已导出到 detection_results_export.csv")
        except Exception as e:
            self.log(f"导出CSV失败: {e}")
            QMessageBox.critical(self, "导出失败", str(e))

    def click_animation(self, button: QPushButton):
        anim = QPropertyAnimation(button, b"geometry", self)
        rect = button.geometry()
        anim.setDuration(120)
        anim.setStartValue(rect)
        anim.setEndValue(rect.adjusted(2, 2, -2, -2))
        anim.setEasingCurve(QEasingCurve.Type.OutBack)
        anim.setLoopCount(1)
        anim.start()

    def log(self, msg):
        print(msg)
        self.log_text.append(msg)
        try:
            self.statusBar.showMessage(msg, 5000)
        except Exception:
            pass

    def closeEvent(self, event):
        self.video_timer.stop()
        self.heartbeat_timer.stop()
        self.fps_timer.stop()
        if self.recording:
            for out in self.recorders:
                out.release()

        for cap in self.captures:
            if cap.isOpened():
                cap.release()

        try:
            if hasattr(self, 'db_conn') and self.db_conn:
                self.db_conn.close()
        except Exception:
            pass

        event.accept()


def main():
    app = QApplication(sys.argv)

    splash_pix = QPixmap(600, 350)
    splash_pix.fill(Qt.GlobalColor.black)
    splash = QLabel()
    splash.setPixmap(splash_pix)
    splash_msg = QSplashScreen(splash_pix)
    splash_msg.showMessage("Machine Vision UI 正在启动...", Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignBottom, Qt.GlobalColor.white)
    splash_msg.show()
    QTimer.singleShot(1200, splash_msg.close)

    window = MachineVisionWindow()
    QTimer.singleShot(1200, window.show)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
