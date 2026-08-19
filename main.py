import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import sqlite3
import threading
import queue
import time
import shutil
import numpy as np

# Import project configurations and ML model engine
from config import *
from model_engine import SportsClassifier

# Global Queue for Thread-Safe GUI Updates
gui_queue = queue.Queue()

def init_db():
    """Initialize SQLite database for user registration and login."""
    conn = sqlite3.connect("sports_meet.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            email TEXT,
            password TEXT
        )
    """)
    conn.commit()
    conn.close()

# Custom helper function to draw smooth rounded rectangles on Tkinter Canvas
def draw_rounded_rect(canvas, x1, y1, x2, y2, radius=15, **kwargs):
    points = [
        x1 + radius, y1,
        x2 - radius, y1,
        x2, y1,
        x2, y1 + radius,
        x2, y2 - radius,
        x2, y2,
        x2 - radius, y2,
        x1 + radius, y2,
        x1, y2,
        x1, y2 - radius,
        x1, y1 + radius,
        x1, y1
    ]
    return canvas.create_polygon(points, **kwargs, smooth=True)

class SportsImageClassifierApp(tk.Tk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.title("Sports Event Image Classifier & Organizer")
        self.geometry("1200x850")
        self.configure(bg=BG_COLOR)
        
        # Make the window non-resizable to keep clean layout or support responsive
        self.minsize(1100, 800)
        
        # Initialize Database
        init_db()
        
        # Initialize ML engine (model loaded in background thread later)
        self.classifier = SportsClassifier(log_callback=self.log_to_engine)
        self.model_loaded = False
        
        # Session State Variables
        self.current_user = None
        self.last_uploaded_image_path = None
        self.last_prediction_result = None
        self.preprocessing_images = {}
        self.init_logs = []
        
        # Thread-safe GUI updater mechanism
        self.check_gui_queue()
        
        # Master container for frames
        self.container = tk.Frame(self, bg=BG_COLOR)
        self.container.pack(side="top", fill="both", expand=True)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)
        
        self.frames = {}
        self.create_all_pages()
        self.show_frame("HomePage")
        
        # Start loading the neural network model in the background
        threading.Thread(target=self.async_load_model, daemon=True).start()

    def create_all_pages(self):
        page_classes = (
            HomePage, MainMenuPage, LoginPage, SignUpPage, DashboardPage,
            AbstractPage, AlgorithmPage, HelpPage, UploadImagePage,
            ProcessingPage, ResultPage, PreprocessingStepsDisplayPage,
            BatchOrganizerPage
        )
        for PageClass in page_classes:
            frame = PageClass(parent=self.container, controller=self)
            self.frames[PageClass.__name__] = frame
            frame.grid(row=0, column=0, sticky="nsew")

    def show_frame(self, page_name):
        frame = self.frames.get(page_name)
        if frame:
            if hasattr(frame, 'on_show'):
                frame.on_show()
            frame.tkraise()

    def async_load_model(self):
        """Asynchronously initialize TensorFlow and load the classification model."""
        try:
            self.classifier.load_model()
            self.model_loaded = True
            self.safe_gui_call(self.log_to_engine, "AI Engine Ready.")
            self.safe_gui_call(self.on_model_ready)
        except Exception as e:
            self.safe_gui_call(messagebox.showerror, "Engine Error", f"Failed to initialize AI Engine:\n{e}")

    def on_model_ready(self):
        batch_page = self.frames.get("BatchOrganizerPage")
        if batch_page:
            batch_page.lbl_progress.config(text="Status: Ready to organize", fg=TEXT_MUTED)

    def log_to_engine(self, message):
        """Send logs to console panels if they exist in active pages."""
        self.safe_gui_call(self._dispatch_log, message)

    def _dispatch_log(self, message):
        self.init_logs.append(message)
        # Update log terminal in BatchOrganizerPage if it exists
        batch_page = self.frames.get("BatchOrganizerPage")
        if batch_page and hasattr(batch_page, "append_log"):
            batch_page.append_log(message)

    # Thread-Safe GUI Communication Utilities
    def safe_gui_call(self, func, *args, **kwargs):
        gui_queue.put(lambda: func(*args, **kwargs))

    def check_gui_queue(self):
        try:
            while True:
                task = gui_queue.get_nowait()
                task()
        except queue.Empty:
            pass
        self.after(100, self.check_gui_queue)

# ==========================================
# CUSTOM STYLED WIDGETS
# ==========================================
class ModernButton(tk.Button):
    """Custom flat styled button with hover glow effects."""
    def __init__(self, master, text, command=None, bg=PANEL_COLOR, fg=TEXT_COLOR, active_bg=BORDER_COLOR, **kwargs):
        super().__init__(
            master, text=text, command=command, bg=bg, fg=fg, activebackground=active_bg,
            activeforeground=TEXT_COLOR, bd=1, relief="flat", font=FONT_SUBHEADING,
            padx=15, pady=8, highlightbackground=BORDER_COLOR, **kwargs
        )
        self.default_bg = bg
        self.active_bg = active_bg
        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)

    def on_enter(self, event):
        self.config(bg=self.active_bg, cursor="hand2")

    def on_leave(self, event):
        self.config(bg=self.default_bg)

# ==========================================
# PAGE CLASSES
# ==========================================

class BasePage(tk.Frame):
    """Base class for frames, setting up standard backgrounds and styles."""
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG_COLOR)
        self.controller = controller


class HomePage(BasePage):
    """Welcome Page replicating student's college documentation branding."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Center Card Canvas simulating glassmorphism
        self.canvas = tk.Canvas(self, bg=BG_COLOR, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.bind("<Configure>", self.draw_bg_elements)

    def draw_bg_elements(self, event=None):
        self.canvas.delete("all")
        w = self.winfo_width()
        h = self.winfo_height()
        if w <= 1 or h <= 1:
            return
            
        # Draw dynamic ambient background glow spheres
        self.canvas.create_oval(-100, -100, 400, 400, fill="#131130", outline="")
        self.canvas.create_oval(w-400, h-400, w+100, h+100, fill="#0d2038", outline="")
        
        # Main Title & Sub-branding card
        card_w, card_h = 900, 680
        x1, y1 = (w - card_w) // 2, (h - card_h) // 2
        x2, y2 = x1 + card_w, y1 + card_h
        
        draw_rounded_rect(self.canvas, x1, y1, x2, y2, radius=20, fill=PANEL_COLOR, outline=BORDER_COLOR, width=2)
        
        # Header text
        self.canvas.create_text(
            w//2, y1 + 50, text="SIR C R REDDY AUTONOMOUS COLLEGE",
            fill=ACCENT_CYAN, font=("Segoe UI", 20, "bold"), justify="center"
        )
        self.canvas.create_text(
            w//2, y1 + 85, text="FOR PG COURSES, ELURU",
            fill=TEXT_COLOR, font=("Segoe UI", 16, "bold"), justify="center"
        )
        self.canvas.create_text(
            w//2, y1 + 115, text="(Affiliated to Adikavi Nannaya University)",
            fill=TEXT_MUTED, font=("Segoe UI", 11, "italic"), justify="center"
        )
        
        # Department & Course Info
        self.canvas.create_text(
            w//2, y1 + 170, text="DEPARTMENT OF COMPUTER APPLICATIONS",
            fill=ACCENT_PURPLE, font=("Segoe UI", 13, "bold"), justify="center"
        )
        self.canvas.create_text(
            w//2, y1 + 200, text="MASTER OF COMPUTER APPLICATIONS (MCA)",
            fill=TEXT_COLOR, font=("Segoe UI", 12, "bold"), justify="center"
        )
        
        # Project Title Banner
        banner_y1 = y1 + 240
        banner_y2 = banner_y1 + 90
        draw_rounded_rect(self.canvas, x1 + 50, banner_y1, x2 - 50, banner_y2, radius=10, fill=BG_COLOR, outline=BORDER_COLOR)
        
        self.canvas.create_text(
            w//2, banner_y1 + 30, text="SPORTS IMAGE CLASSIFICATION & BATCH ORGANIZER",
            fill="#ffffff", font=("Segoe UI", 18, "bold"), justify="center"
        )
        self.canvas.create_text(
            w//2, banner_y1 + 60, text="Powered by Deep Learning Convolutional Neural Networks (CNN)",
            fill=TEXT_MUTED, font=("Segoe UI", 10), justify="center"
        )
        
        # Student & Guide Details columns
        self.canvas.create_text(
            x1 + 80, y1 + 400, text="PROJECT GUIDE:",
            fill=ACCENT_CYAN, font=("Segoe UI", 11, "bold"), anchor="w"
        )
        self.canvas.create_text(
            x1 + 80, y1 + 430, text="Mrs. K ANURADHA MADAM\nAssociate Professor\nDept. of Computer Applications",
            fill=TEXT_COLOR, font=FONT_BODY, anchor="nw", justify="left"
        )
        
        self.canvas.create_text(
            x2 - 380, y1 + 400, text="SUBMITTED BY:",
            fill=ACCENT_PURPLE, font=("Segoe UI", 11, "bold"), anchor="w"
        )
        self.canvas.create_text(
            x2 - 380, y1 + 430, text="TANNA DIVYA SRI\nRegd. No: 9240102\nMCA (2024 - 2026 Batch)",
            fill=TEXT_COLOR, font=FONT_BODY, anchor="nw", justify="left"
        )
        
        # Separator line
        self.canvas.create_line(x1 + 50, y1 + 530, x2 - 50, y1 + 530, fill=BORDER_COLOR)
        
        # Re-draw Buttons using Window Embeds on Canvas
        btn_frame = tk.Frame(self, bg=PANEL_COLOR)
        btn_frame.place(x=w//2, y=y2 - 80, anchor="center")
        
        ModernButton(
            btn_frame, text="PROCEED TO SYSTEM", bg=ACCENT_PURPLE, fg="#ffffff", active_bg="#8b5cf6",
            command=lambda: self.controller.show_frame("MainMenuPage")
        ).pack(side="left", padx=20)
        
        ModernButton(
            btn_frame, text="EXIT APPLICATION", bg=PANEL_COLOR, fg=TEXT_MUTED, active_bg=ACCENT_RED,
            command=self.controller.destroy
        ).pack(side="left", padx=20)


class MainMenuPage(BasePage):
    """Academic Main Menu allowing navigation to login, abstract, algorithm, or help."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Layout splits screen into side panel design
        # Sidebar Panel
        self.sidebar = tk.Frame(self, bg=PANEL_COLOR, width=280, highlightbackground=BORDER_COLOR, highlightthickness=1)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        
        lbl_menu = tk.Label(self.sidebar, text="SYSTEM MENU", font=FONT_HEADING, bg=PANEL_COLOR, fg=ACCENT_CYAN)
        lbl_menu.pack(pady=40)
        
        # Sidebar Navigation Buttons
        self.btn_login = ModernButton(self.sidebar, text="🔑  User Login", command=lambda: self.controller.show_frame("LoginPage"))
        self.btn_login.pack(fill="x", padx=20, pady=10)
        
        self.btn_register = ModernButton(self.sidebar, text="📝  New Register", command=lambda: self.controller.show_frame("SignUpPage"))
        self.btn_register.pack(fill="x", padx=20, pady=10)
        
        ModernButton(self.sidebar, text="📖  Project Abstract", command=lambda: self.controller.show_frame("AbstractPage")).pack(fill="x", padx=20, pady=10)
        ModernButton(self.sidebar, text="📊  CNN Flowchart", command=lambda: self.controller.show_frame("AlgorithmPage")).pack(fill="x", padx=20, pady=10)
        ModernButton(self.sidebar, text="❓  Help & Instructions", command=lambda: self.controller.show_frame("HelpPage")).pack(fill="x", padx=20, pady=10)
        
        tk.Frame(self.sidebar, bg=BORDER_COLOR, height=1).pack(fill="x", padx=20, pady=30)
        
        ModernButton(self.sidebar, text="↩️  Back to Welcome", bg=BG_COLOR, fg=TEXT_MUTED, command=lambda: self.controller.show_frame("HomePage")).pack(fill="x", padx=20)
        
        # Center Display panel showcasing details
        self.center_panel = tk.Frame(self, bg=BG_COLOR)
        self.center_panel.pack(side="left", fill="both", expand=True)
        
        # Content Title
        title_label = tk.Label(
            self.center_panel, text="Sports Image Classification & Organization System",
            font=FONT_TITLE, bg=BG_COLOR, fg=TEXT_COLOR, justify="center"
        )
        title_label.pack(pady=50)
        
        # Card describing requirements
        desc_card = tk.Frame(self.center_panel, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR, highlightcolor=BORDER_COLOR)
        desc_card.pack(padx=60, fill="both", expand=True, pady=(0, 60))
        
        lbl_welcome = tk.Label(
            desc_card, text="Welcome to the Sports Event AI Suite", font=FONT_HEADING, bg=PANEL_COLOR, fg=ACCENT_PURPLE
        )
        lbl_welcome.pack(pady=(30, 20))
        
        bullet_style = {"bg": PANEL_COLOR, "fg": TEXT_COLOR, "font": FONT_BODY, "anchor": "w", "justify": "left"}
        
        tk.Label(desc_card, text="Please register or log in to unlock full features:", **bullet_style).pack(fill="x", padx=40, pady=10)
        tk.Label(desc_card, text="• Single Image Classifier: Browse an image and view real-time CNN prediction.", **bullet_style).pack(fill="x", padx=60, pady=5)
        tk.Label(desc_card, text="• Image Preprocessing Steps: Detailed review of RGB conversion, resizing and array shapes.", **bullet_style).pack(fill="x", padx=60, pady=5)
        tk.Label(desc_card, text="• Batch Image Organizer: Auto-organize 2,000–10,000 sports images into directory folders.", **bullet_style).pack(fill="x", padx=60, pady=5)
        tk.Label(desc_card, text="• High-Fidelity Stats: Real-time progress tracker, distribution charts, and logs.", **bullet_style).pack(fill="x", padx=60, pady=5)
        
        # Bottom credentials footer
        lbl_footer = tk.Label(
            desc_card, text="Department of Computer Applications — Sir C R Reddy College",
            font=FONT_MUTED_BODY, bg=PANEL_COLOR, fg=TEXT_MUTED
        )
        lbl_footer.pack(side="bottom", pady=30)

    def on_show(self):
        """Update button labels and routes dynamically if user is logged in."""
        if self.controller.current_user:
            self.btn_login.config(text="🖥️  Dashboard", command=lambda: self.controller.show_frame("DashboardPage"))
            self.btn_register.config(text="🚪  Logout Session", command=self.logout_session)
        else:
            self.btn_login.config(text="🔑  User Login", command=lambda: self.controller.show_frame("LoginPage"))
            self.btn_register.config(text="📝  New Register", command=lambda: self.controller.show_frame("SignUpPage"))

    def logout_session(self):
        self.controller.current_user = None
        messagebox.showinfo("Session Cleared", "You have logged out successfully.")
        self.on_show()


class LoginPage(BasePage):
    """User Login screen validating credentials against the SQLite database."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Modern Card Panel in center
        card = tk.Frame(self, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        card.place(relx=0.5, rely=0.5, anchor="center", width=420, height=450)
        
        tk.Label(card, text="USER LOGIN", font=FONT_TITLE, bg=PANEL_COLOR, fg=ACCENT_CYAN).pack(pady=(40, 30))
        
        # Username Field
        lbl_user = tk.Label(card, text="Username:", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=TEXT_COLOR)
        lbl_user.pack(anchor="w", padx=40, pady=(10, 5))
        self.ent_user = tk.Entry(card, font=FONT_BODY, bg=BG_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, bd=1, relief="flat")
        self.ent_user.pack(fill="x", padx=40, ipady=8)
        
        # Password Field
        lbl_pass = tk.Label(card, text="Password:", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=TEXT_COLOR)
        lbl_pass.pack(anchor="w", padx=40, pady=(20, 5))
        self.ent_pass = tk.Entry(card, show="*", font=FONT_BODY, bg=BG_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, bd=1, relief="flat")
        self.ent_pass.pack(fill="x", padx=40, ipady=8)
        
        # Action Buttons
        btn_frame = tk.Frame(card, bg=PANEL_COLOR)
        btn_frame.pack(fill="x", padx=40, pady=40)
        
        ModernButton(btn_frame, text="Login", bg=ACCENT_PURPLE, command=self.perform_login).pack(side="left", fill="x", expand=True, padx=(0, 10))
        ModernButton(btn_frame, text="Cancel", bg=BG_COLOR, command=lambda: self.controller.show_frame("MainMenuPage")).pack(side="left", fill="x", expand=True, padx=(10, 0))
        
        # Toggle Sign Up link
        lbl_toggle = tk.Label(card, text="Don't have an account? Sign Up", font=FONT_MUTED_BODY, bg=PANEL_COLOR, fg=ACCENT_CYAN, cursor="hand2")
        lbl_toggle.pack(pady=10)
        lbl_toggle.bind("<Button-1>", lambda e: self.controller.show_frame("SignUpPage"))

    def perform_login(self):
        username = self.ent_user.get().strip()
        password = self.ent_pass.get().strip()
        
        if not username or not password:
            messagebox.showwarning("Incomplete Fields", "Please enter both username and password.")
            return
            
        conn = sqlite3.connect("sports_meet.db")
        cursor = conn.cursor()
        cursor.execute("SELECT password FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        conn.close()
        
        if row and row[0] == password:
            self.controller.current_user = username
            messagebox.showinfo("Success", f"Login successful! Welcome {username}.")
            self.controller.show_frame("DashboardPage")
        else:
            messagebox.showerror("Error", "Invalid username or password.")

    def on_show(self):
        self.ent_user.delete(0, tk.END)
        self.ent_pass.delete(0, tk.END)


class SignUpPage(BasePage):
    """User registration page writing credentials into SQLite."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        card = tk.Frame(self, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        card.place(relx=0.5, rely=0.5, anchor="center", width=420, height=600)
        
        tk.Label(card, text="CREATE ACCOUNT", font=FONT_TITLE, bg=PANEL_COLOR, fg=ACCENT_PURPLE).pack(pady=(30, 20))
        
        # Fields
        self.fields = {}
        fields_def = [
            ("Username:", "user"),
            ("Email Address:", "email"),
            ("Password:", "pass"),
            ("Confirm Password:", "confirm")
        ]
        
        for label, name in fields_def:
            lbl = tk.Label(card, text=label, font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=TEXT_COLOR)
            lbl.pack(anchor="w", padx=40, pady=(10, 3))
            
            show_char = "*" if "pass" in name or "confirm" in name else ""
            entry = tk.Entry(card, show=show_char, font=FONT_BODY, bg=BG_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, bd=1, relief="flat")
            entry.pack(fill="x", padx=40, ipady=6)
            self.fields[name] = entry
            
        # Action Buttons
        btn_frame = tk.Frame(card, bg=PANEL_COLOR)
        btn_frame.pack(fill="x", padx=40, pady=20)
        
        ModernButton(btn_frame, text="Register", bg=ACCENT_PURPLE, command=self.perform_registration).pack(side="left", fill="x", expand=True, padx=(0, 10))
        ModernButton(btn_frame, text="Back to Login", bg=BG_COLOR, command=lambda: self.controller.show_frame("LoginPage")).pack(side="left", fill="x", expand=True, padx=(10, 0))

    def perform_registration(self):
        username = self.fields["user"].get().strip()
        email = self.fields["email"].get().strip()
        password = self.fields["pass"].get().strip()
        confirm = self.fields["confirm"].get().strip()
        
        if not username or not email or not password or not confirm:
            messagebox.showwarning("Incomplete Fields", "All fields are required.")
            return
            
        if password != confirm:
            messagebox.showerror("Error", "Passwords do not match.")
            return
            
        try:
            conn = sqlite3.connect("sports_meet.db")
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users VALUES (?, ?, ?)", (username, email, password))
            conn.commit()
            conn.close()
            messagebox.showinfo("Success", "Registration successful! You can now log in.")
            self.controller.show_frame("LoginPage")
        except sqlite3.IntegrityError:
            messagebox.showerror("Error", "Username already exists. Please choose another.")

    def on_show(self):
        for entry in self.fields.values():
            entry.delete(0, tk.END)


class DashboardPage(BasePage):
    """Post-login menu routing to Single Predict or Batch Organizer."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        lbl_welcome = tk.Label(self, text="DASHBOARD CONTROL", font=FONT_TITLE, bg=BG_COLOR, fg=TEXT_COLOR)
        lbl_welcome.pack(pady=45)
        
        self.lbl_user_banner = tk.Label(self, text="Signed in as: Admin", font=FONT_SUBHEADING, bg=BG_COLOR, fg=ACCENT_CYAN)
        self.lbl_user_banner.pack(pady=(0, 30))
        
        # Split Frame for Cards
        cards_frame = tk.Frame(self, bg=BG_COLOR)
        cards_frame.pack(fill="both", expand=True, padx=80, pady=20)
        
        # Card 1: Single Predictor
        card1 = tk.Frame(cards_frame, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        card1.pack(side="left", fill="both", expand=True, padx=20)
        
        tk.Label(card1, text="Single Image Classifier", font=FONT_HEADING, bg=PANEL_COLOR, fg=ACCENT_CYAN).pack(pady=40)
        tk.Label(
            card1, text="Upload individual image files to test neural network classification accuracy, view prediction scores, and analyze step-by-step image matrix preprocessing filters.",
            font=FONT_BODY, bg=PANEL_COLOR, fg=TEXT_COLOR, wraplength=350, justify="center"
        ).pack(pady=20, padx=20)
        
        ModernButton(card1, text="Launch Single Predictor", bg=ACCENT_CYAN, fg="#0c0f1d", command=lambda: self.controller.show_frame("UploadImagePage")).pack(pady=40)

        # Card 2: Batch Organizer
        card2 = tk.Frame(cards_frame, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        card2.pack(side="right", fill="both", expand=True, padx=20)
        
        tk.Label(card2, text="Batch Event Organizer", font=FONT_HEADING, bg=PANEL_COLOR, fg=ACCENT_PURPLE).pack(pady=40)
        tk.Label(
            card2, text="Classify and organize collections of 2,000–10,000 mixed sports photos. Automatically creates categorized folder structures and sorts files natively on your computer disk.",
            font=FONT_BODY, bg=PANEL_COLOR, fg=TEXT_COLOR, wraplength=350, justify="center"
        ).pack(pady=20, padx=20)
        
        ModernButton(card2, text="Launch Batch Organizer", bg=ACCENT_PURPLE, fg="#ffffff", command=lambda: self.controller.show_frame("BatchOrganizerPage")).pack(pady=40)
        
        # Footer Frame
        footer = tk.Frame(self, bg=BG_COLOR)
        footer.pack(fill="x", side="bottom", pady=40)
        
        ModernButton(footer, text="↩️  Back to Menu", bg=PANEL_COLOR, command=lambda: self.controller.show_frame("MainMenuPage")).pack(side="left", padx=50)
        ModernButton(footer, text="🚪  Log Out", bg=PANEL_COLOR, fg=ACCENT_RED, command=self.logout).pack(side="right", padx=50)

    def on_show(self):
        user = self.controller.current_user or "Guest"
        self.lbl_user_banner.config(text=f"Session Active: {user}")

    def logout(self):
        self.controller.current_user = None
        messagebox.showinfo("Logged Out", "Session ended. Returning to Main Menu.")
        self.controller.show_frame("MainMenuPage")


class AbstractPage(BasePage):
    """Academic Abstract text representation."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        tk.Label(self, text="PROJECT ABSTRACT", font=FONT_TITLE, bg=BG_COLOR, fg=ACCENT_CYAN).pack(pady=30)
        
        card = tk.Frame(self, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        card.pack(fill="both", expand=True, padx=60, pady=(0, 30))
        
        # Scrollable Text Area
        text_area = tk.Text(card, font=FONT_BODY, bg=PANEL_COLOR, fg=TEXT_COLOR, wrap="word", relief="flat")
        text_area.pack(side="left", fill="both", expand=True, padx=25, pady=25)
        
        scroll = ttk.Scrollbar(card, command=text_area.yview)
        scroll.pack(side="right", fill="y")
        text_area.config(yscrollcommand=scroll.set)
        
        abstract_content = """This project presents an intelligent deep learning-based desktop application for Sports Image Classification & Automatic Organization. 

In campus sports meets, photographers generate voluminous imagery (typically 2,000 to 10,000 photos) mixed across various sports disciplines such as Cricket, Football, Basketball, Volleyball, and Tennis. Manual classification and cataloging into corresponding folders represents a highly laborious, error-prone administrative overhead taking several hours.

To solve this challenge, we present an automated organizer implementing deep Convolutional Neural Networks (CNN). The system features dual operational workflows:
1. Single Image Predictor: Providing high-fidelity classification, confidence scores, and real-time visualization of image matrix transforms (RGB conversion, resizing to standard dimensions, pixel normalization, and shape expansions).
2. Batch Event Organizer: A multithreaded disk processor enabling users to select directory trees, evaluate files against configurable thresholds, display real-time console status charts, and execute native File I/O organization (copy/move sorting) without blocking the Graphical User Interface (GUI).

The model leverages standard transfer learning frameworks (MobileNetV2 pre-trained on ImageNet) to extract high-level spatial visual features (sports balls, racket implements, pitches, player postures, and jerseys) to achieve high accuracy and fast processing speeds (millisecond latency per file). The system provides structured directory organization, improving administrative efficiency and digital asset cataloging.
"""
        text_area.insert("1.0", abstract_content)
        text_area.config(state="disabled")
        
        ModernButton(self, text="↩️  Return to Menu", command=lambda: self.controller.show_frame("MainMenuPage")).pack(pady=20)


class AlgorithmPage(BasePage):
    """Flowchart display using Tkinter Canvas shapes."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        tk.Label(self, text="CNN PROCESSING ALGORITHM", font=FONT_TITLE, bg=BG_COLOR, fg=ACCENT_PURPLE).pack(pady=25)
        
        # Canvas to draw steps flowchart dynamically
        self.canvas = tk.Canvas(self, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        self.canvas.pack(fill="both", expand=True, padx=60, pady=(0, 20))
        self.bind("<Configure>", self.draw_flowchart)
        
        ModernButton(self, text="↩️  Return to Menu", command=lambda: self.controller.show_frame("MainMenuPage")).pack(pady=15)

    def draw_flowchart(self, event=None):
        self.canvas.delete("all")
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w <= 1 or h <= 1:
            return
            
        steps = [
            ("1. Input Image File", "Reads raw file path from disk (JPG/PNG formats)"),
            ("2. RGB Color Conversion", "Transforms OpenCV default BGR channel matrices to standard RGB"),
            ("3. Dimensional Resizing", "Resizes matrices to 150x150 (Custom model) or 224x224 (MobileNetV2)"),
            ("4. Array Conversion", "Converts PIL Image files into structured NumPy array vectors"),
            ("5. Pixel Normalization", "Divides values by 255.0 to scale pixel inputs between [0, 1] range"),
            ("6. Batch Dims Expansion", "Adds a 4th axis dimension using np.expand_dims to create tensor batch inputs"),
            ("7. Model Inference", "Feeds matrices into CNN neural layers to output Softmax class probabilities"),
            ("8. Mapping & File Output", "Extracts top-match predicted sports label and writes file natively into folder")
        ]
        
        card_w = 460
        card_h = 55
        spacing = 15
        
        start_y = (h - (len(steps) * (card_h + spacing))) // 2
        
        for i, (title, desc) in enumerate(steps):
            cx = w // 2
            cy = start_y + i * (card_h + spacing) + (card_h // 2)
            
            x1, y1 = cx - (card_w // 2), cy - (card_h // 2)
            x2, y2 = x1 + card_w, y1 + card_h
            
            # Connective arrows
            if i < len(steps) - 1:
                self.canvas.create_line(cx, y2, cx, y2 + spacing, arrow="last", fill=ACCENT_CYAN, width=2)
                
            # Draw card bubble
            draw_rounded_rect(self.canvas, x1, y1, x2, y2, radius=8, fill=BG_COLOR, outline=BORDER_COLOR)
            
            # Step Number / Text
            self.canvas.create_text(x1 + 20, cy, text=title, fill=ACCENT_CYAN, font=FONT_SUBHEADING, anchor="w")
            self.canvas.create_text(x1 + 210, cy, text=desc, fill=TEXT_COLOR, font=("Segoe UI", 9), anchor="w")


class HelpPage(BasePage):
    """Academic Help & Troubleshooting guide."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        tk.Label(self, text="HELP & DIRECTIONS", font=FONT_TITLE, bg=BG_COLOR, fg=TEXT_COLOR).pack(pady=30)
        
        card = tk.Frame(self, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        card.pack(fill="both", expand=True, padx=60, pady=(0, 30))
        
        text_area = tk.Text(card, font=FONT_BODY, bg=PANEL_COLOR, fg=TEXT_COLOR, wrap="word", relief="flat")
        text_area.pack(side="left", fill="both", expand=True, padx=25, pady=25)
        
        scroll = ttk.Scrollbar(card, command=text_area.yview)
        scroll.pack(side="right", fill="y")
        text_area.config(yscrollcommand=scroll.set)
        
        help_content = """GUIDE FOR BATCH EVENT ORGANIZATION:
--------------------------------------------------
1. Access the Dashboard: Sign in using your registered credentials.
2. Open Batch Organizer: Click the 'Launch Batch Organizer' module.
3. Choose Directories:
   - Click 'Browse Source' to locate the folder containing the mixed sports photographs.
   - Click 'Browse Destination' to select a folder where you want to write the organized subdirectories.
4. Set Rules:
   - Mode (Copy): Keep your original camera images intact, replicating them inside sport categories.
   - Mode (Move): Re-route files directly, removing files from the source root.
   - Confidence threshold: Configure a classification reliability slider (default 40%). Images under this limit automatically sort into 'Unclassified'.
5. Execute System: Click 'START BATCH PROCESS'. Track metrics (elapsed time, queue speeds, chart ratios) in real-time.
6. Verify output folders: Navigate on your PC disk to view sorted sub-folders (Cricket, Football, Basketball, Volleyball, Tennis).

TROUBLESHOOTING AI ENGINE:
--------------------------------------------------
• AI initialization delay: During the first startup, TensorFlow is loaded asynchronously, which might take 3 to 10 seconds depending on system hardware.
• Model Weights Download: If running the 5-sport classifier for the first time, MobileNetV2 weights are automatically fetched from official Google repositories. An internet connection is required for this initial boot.
• Custom model.h5: To use your trained CNN model, place the Keras output file 'model.h5' inside the same folder as this application script. The system will automatically detect it upon startup.
"""
        text_area.insert("1.0", help_content)
        text_area.config(state="disabled")
        
        ModernButton(self, text="↩️  Return to Menu", command=lambda: self.controller.show_frame("MainMenuPage")).pack(pady=20)


class UploadImagePage(BasePage):
    """File Uploader page for Single Predict option."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        tk.Label(self, text="SINGLE IMAGE PREDICTOR", font=FONT_TITLE, bg=BG_COLOR, fg=ACCENT_CYAN).pack(pady=25)
        
        # Center panel
        self.panel = tk.Frame(self, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        self.panel.pack(fill="both", expand=True, padx=80, pady=(0, 20))
        
        self.lbl_instruction = tk.Label(
            self.panel, text="Upload Sports Image for Neural Network Prediction",
            font=FONT_HEADING, bg=PANEL_COLOR, fg=TEXT_COLOR
        )
        self.lbl_instruction.pack(pady=20)
        
        # Thumbnail Frame
        self.thumb_frame = tk.Frame(self.panel, bg=BG_COLOR, bd=1, relief="solid", width=400, height=300)
        self.thumb_frame.pack(pady=20)
        self.thumb_frame.pack_propagate(False)
        
        self.lbl_thumb = tk.Label(self.thumb_frame, text="No image selected", font=FONT_MUTED_BODY, bg=BG_COLOR, fg=TEXT_MUTED)
        self.lbl_thumb.pack(fill="both", expand=True)
        
        # Control Buttons
        self.btn_frame = tk.Frame(self.panel, bg=PANEL_COLOR)
        self.btn_frame.pack(pady=35)
        
        ModernButton(self.btn_frame, text="📁  Select Image", bg=PANEL_COLOR, command=self.browse_file).pack(side="left", padx=15)
        
        self.btn_predict = ModernButton(
            self.btn_frame, text="🧠  Run Prediction", bg=ACCENT_PURPLE, fg="#ffffff",
            active_bg="#8b5cf6", command=self.run_prediction
        )
        self.btn_predict.pack(side="left", padx=15)
        
        # Navigation
        footer = tk.Frame(self, bg=BG_COLOR)
        footer.pack(fill="x", side="bottom", pady=20)
        ModernButton(footer, text="↩️  Back to Dashboard", command=lambda: self.controller.show_frame("DashboardPage")).pack(side="left", padx=50)

    def on_show(self):
        self.controller.last_uploaded_image_path = None
        self.lbl_thumb.config(image='', text="No image selected")
        self.btn_predict.config(state="disabled")

    def browse_file(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp")])
        if path:
            self.controller.last_uploaded_image_path = path
            
            # Load and display thumbnail
            try:
                img = Image.open(path)
                img.thumbnail((380, 280))
                self.tk_thumb = ImageTk.PhotoImage(img)
                self.lbl_thumb.config(image=self.tk_thumb, text="")
                self.btn_predict.config(state="normal")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image preview:\n{e}")

    def run_prediction(self):
        if not self.controller.model_loaded:
            messagebox.showwarning("Engine Busy", "AI Engine is still loading in the background. Please wait a moment.")
            return
            
        self.controller.show_frame("ProcessingPage")


class ProcessingPage(BasePage):
    """Loading transition state page simulating neural network processing."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Ambient UI elements
        tk.Label(self, text="CNN CLASSIFICATION ENGINE", font=FONT_TITLE, bg=BG_COLOR, fg=ACCENT_PURPLE).pack(pady=80)
        
        card = tk.Frame(self, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        card.place(relx=0.5, rely=0.5, anchor="center", width=500, height=280)
        
        tk.Label(card, text="Processing Image Matrices...", font=FONT_HEADING, bg=PANEL_COLOR, fg=TEXT_COLOR).pack(pady=(40, 20))
        tk.Label(
            card, text="Performing color space conversions, resizing tensors, scaling pixels, and computing Softmax visual features.",
            font=FONT_BODY, bg=PANEL_COLOR, fg=TEXT_MUTED, wraplength=400, justify="center"
        ).pack(pady=(0, 30))
        
        # Styled Progress Bar
        self.prog = ttk.Progressbar(card, orient="horizontal", length=380, mode="indeterminate")
        self.prog.pack()
        
    def on_show(self):
        self.prog.start(12)
        # Execute actual inference on a separate thread to prevent Tkinter freezing
        threading.Thread(target=self.async_inference, daemon=True).start()

    def async_inference(self):
        # Allow UI animation to breathe
        time.sleep(1.2)
        
        path = self.controller.last_uploaded_image_path
        try:
            label, conf, steps = self.controller.classifier.predict(path)
            
            # Post success states back to Main Thread safely
            self.controller.last_prediction_result = (label, conf)
            self.controller.preprocessing_images = steps
            
            self.controller.safe_gui_call(self.on_inference_complete)
        except Exception as e:
            self.controller.safe_gui_call(self.on_inference_failed, e)

    def on_inference_complete(self):
        self.prog.stop()
        self.controller.show_frame("ResultPage")

    def on_inference_failed(self, error):
        self.prog.stop()
        messagebox.showerror("Prediction Error", f"Model prediction failed:\n{error}")
        self.controller.show_frame("UploadImagePage")


class ResultPage(BasePage):
    """Result Page displaying prediction classification and scores."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        tk.Label(self, text="PREDICTION RESULT", font=FONT_TITLE, bg=BG_COLOR, fg=TEXT_COLOR).pack(pady=25)
        
        self.panel = tk.Frame(self, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        self.panel.pack(fill="both", expand=True, padx=80, pady=(0, 20))
        
        # Horizontal Split Panel
        self.left_col = tk.Frame(self.panel, bg=PANEL_COLOR)
        self.left_col.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        
        # Image Display frame
        self.frame_img = tk.Frame(self.left_col, bg=BG_COLOR, bd=1, relief="solid", width=380, height=280)
        self.frame_img.pack(pady=20)
        self.frame_img.pack_propagate(False)
        self.lbl_img = tk.Label(self.frame_img, bg=BG_COLOR)
        self.lbl_img.pack(fill="both", expand=True)
        
        self.right_col = tk.Frame(self.panel, bg=PANEL_COLOR)
        self.right_col.pack(side="right", fill="both", expand=True, padx=20, pady=20)
        
        # Metric Labels
        self.lbl_label = tk.Label(self.right_col, text="Classified: Football", font=FONT_TITLE, bg=PANEL_COLOR, fg=ACCENT_CYAN, anchor="w")
        self.lbl_label.pack(fill="x", pady=(40, 15))
        
        self.lbl_score = tk.Label(self.right_col, text="Confidence Match: 95.5%", font=FONT_HEADING, bg=PANEL_COLOR, fg=TEXT_COLOR, anchor="w")
        self.lbl_score.pack(fill="x", pady=15)
        
        lbl_msg = tk.Label(self.right_col, text="Status: Prediction Successful", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=ACCENT_GREEN, anchor="w")
        lbl_msg.pack(fill="x", pady=15)
        
        # Action Buttons
        self.btn_steps = ModernButton(
            self.right_col, text="🔍  View Preprocessing Steps", bg=PANEL_COLOR,
            command=lambda: self.controller.show_frame("PreprocessingStepsDisplayPage")
        )
        self.btn_steps.pack(anchor="w", pady=30)
        
        # Navigation
        footer = tk.Frame(self, bg=BG_COLOR)
        footer.pack(fill="x", side="bottom", pady=20)
        ModernButton(footer, text="📁  Predict Another Image", command=lambda: self.controller.show_frame("UploadImagePage")).pack(side="left", padx=50)
        ModernButton(footer, text="↩️  Back to Dashboard", command=lambda: self.controller.show_frame("DashboardPage")).pack(side="right", padx=50)

    def on_show(self):
        path = self.controller.last_uploaded_image_path
        result = self.controller.last_prediction_result
        if path and result:
            label, conf = result
            self.lbl_label.config(text=f"Classified: {label}")
            self.lbl_score.config(text=f"Confidence Match: {conf * 100:.2f}%")
            
            # Display image thumbnail
            try:
                img = Image.open(path)
                img.thumbnail((360, 260))
                self.tk_img = ImageTk.PhotoImage(img)
                self.lbl_img.config(image=self.tk_img)
            except Exception as e:
                self.lbl_img.config(text=f"Failed loading image:\n{e}", image='')


class PreprocessingStepsDisplayPage(BasePage):
    """Academic page displaying array matrix details for each conversion step."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        tk.Label(self, text="IMAGE PREPROCESSING MATRICES", font=FONT_TITLE, bg=BG_COLOR, fg=ACCENT_CYAN).pack(pady=20)
        
        self.panel = tk.Frame(self, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        self.panel.pack(fill="both", expand=True, padx=50, pady=(0, 20))
        
        # Left column: step selection
        self.steps_list = tk.Frame(self.panel, bg=PANEL_COLOR, width=220, highlightbackground=BORDER_COLOR, highlightthickness=1)
        self.steps_list.pack(side="left", fill="both")
        self.steps_list.pack_propagate(False)
        
        tk.Label(self.steps_list, text="PREPROCESSING STEPS", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=ACCENT_PURPLE).pack(pady=15)
        
        self.step_buttons_frame = tk.Frame(self.steps_list, bg=PANEL_COLOR)
        self.step_buttons_frame.pack(fill="both", expand=True, padx=10)
        
        # Center panel: Displaying image step matrix preview + statistics info
        self.preview_panel = tk.Frame(self.panel, bg=BG_COLOR)
        self.preview_panel.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        
        self.lbl_step_title = tk.Label(self.preview_panel, text="Step Detail", font=FONT_HEADING, bg=BG_COLOR, fg=ACCENT_CYAN)
        self.lbl_step_title.pack(anchor="w", pady=(0, 10))
        
        # Step details description
        self.lbl_step_desc = tk.Label(self.preview_panel, text="", font=FONT_BODY, bg=BG_COLOR, fg=TEXT_COLOR, justify="left", anchor="w")
        self.lbl_step_desc.pack(fill="x", pady=(0, 15))
        
        self.img_frame = tk.Frame(self.preview_panel, bg=PANEL_COLOR, bd=1, relief="solid", width=350, height=250)
        self.img_frame.pack(pady=10)
        self.img_frame.pack_propagate(False)
        
        self.lbl_matrix_img = tk.Label(self.img_frame, bg=PANEL_COLOR)
        self.lbl_matrix_img.pack(fill="both", expand=True)
        
        self.lbl_shape = tk.Label(self.preview_panel, text="Matrix Shape: N/A", font=FONT_SUBHEADING, bg=BG_COLOR, fg=ACCENT_PURPLE)
        self.lbl_shape.pack(pady=15)
        
        # Navigation
        footer = tk.Frame(self, bg=BG_COLOR)
        footer.pack(fill="x", side="bottom", pady=20)
        ModernButton(footer, text="Back to Prediction Result", command=lambda: self.controller.show_frame("ResultPage")).pack(pady=5)

        self.step_descriptions = {
            'Original': "Initial BGR matrix layout read from the disk by OpenCV library.",
            'RGB Conversion': "Transforms BGR pixel formats to standard RGB arrays for proper neural network color rendering.",
            'Resized (150x150)': "Reduces image resolution dimensions to exactly 150x150 to feed custom CNN layers.",
            'Resized (224x224)': "Reduces image resolution dimensions to 224x224 matching MobileNetV2 input tensors.",
            'Conversion to Array': "Structures the RGB image grid matrix into mathematical floating-point multidimensional arrays.",
            'Normalization': "Scales array numbers dividing by 255.0 to map value coordinates into [0.0, 1.0] neural normalization thresholds.",
            'Model Input Prepared': "Expands input arrays into a 4D batch structure shape: [1, height, width, channels] for prediction."
        }

    def on_show(self):
        # Clear step selection buttons
        for widget in self.step_buttons_frame.winfo_children():
            widget.destroy()
            
        steps = self.controller.preprocessing_images
        if not steps:
            return
            
        # Dynamically create buttons based on existing steps
        first_step = None
        for step_name in steps.keys():
            if first_step is None:
                first_step = step_name
            btn = ModernButton(
                self.step_buttons_frame, text=step_name, bg=PANEL_COLOR,
                command=lambda s=step_name: self.display_step(s)
            )
            btn.pack(fill="x", pady=5)
            
        if first_step:
            self.display_step(first_step)

    def display_step(self, step_name):
        steps = self.controller.preprocessing_images
        matrix_data = steps.get(step_name)
        if matrix_data is None:
            return
            
        self.lbl_step_title.config(text=f"Selected: {step_name}")
        self.lbl_step_desc.config(text=self.step_descriptions.get(step_name, "Image processing matrix transformation step."))
        
        # Display array shape details
        if isinstance(matrix_data, np.ndarray):
            shape_str = f"Matrix Array Shape: {matrix_data.shape}  |  Type: {matrix_data.dtype}"
        else:
            # If it's PIL Image
            shape_str = f"Image Size Dimensions: {matrix_data.size}  |  Format: PIL Object"
        self.lbl_shape.config(text=shape_str)
        
        # Display image preview for the matrix step
        try:
            if isinstance(matrix_data, np.ndarray):
                # Convert back to standard display range [0, 255] if normalized
                if matrix_data.max() <= 1.0:
                    scaled = (matrix_data * 255).astype(np.uint8)
                else:
                    scaled = matrix_data.astype(np.uint8)
                
                # Check dimensions for display
                if len(scaled.shape) == 4: # batch dimension present
                    scaled = scaled[0]
                img = Image.fromarray(scaled)
            else:
                img = matrix_data
                
            img.thumbnail((330, 230))
            self.tk_matrix_img = ImageTk.PhotoImage(img)
            self.lbl_matrix_img.config(image=self.tk_matrix_img, text="")
        except Exception as e:
            self.lbl_matrix_img.config(text=f"No preview available for matrix structure:\n{e}", image='')


class BatchOrganizerPage(BasePage):
    """Batch Organizer Page providing bulk photo classification and folder organization."""
    def __init__(self, parent, controller):
        super().__init__(parent, controller)
        
        # Thread control flags
        self.processing = False
        self.paused = False
        self.stop_requested = False
        
        tk.Label(self, text="BATCH EVENT IMAGE ORGANIZER", font=FONT_TITLE, bg=BG_COLOR, fg=ACCENT_PURPLE).pack(pady=15)
        
        # Core split layouts
        self.panel = tk.Frame(self, bg=BG_COLOR)
        self.panel.pack(fill="both", expand=True, padx=40, pady=(0, 10))
        
        # LEFT COLUMN - Control Panel Setup
        self.left_col = tk.Frame(self.panel, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        self.left_col.pack(side="left", fill="both", expand=True, padx=10, pady=5)
        
        tk.Label(self.left_col, text="ORGANIZATION SETUP", font=FONT_HEADING, bg=PANEL_COLOR, fg=ACCENT_CYAN).pack(pady=15)
        
        # Folder selectors
        # Source Directory Path
        tk.Label(self.left_col, text="Source Folder (mixed images):", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=TEXT_COLOR).pack(anchor="w", padx=20, pady=(10, 5))
        f_src = tk.Frame(self.left_col, bg=PANEL_COLOR)
        f_src.pack(fill="x", padx=20)
        self.ent_src = tk.Entry(f_src, font=FONT_BODY, bg=BG_COLOR, fg=TEXT_COLOR, bd=1, relief="flat")
        self.ent_src.pack(side="left", fill="x", expand=True, ipady=6)
        ModernButton(f_src, text="Browse", bg=BORDER_COLOR, command=self.browse_src).pack(side="right", padx=(5, 0))
        
        # Destination Directory Path
        tk.Label(self.left_col, text="Destination Folder (organized folders):", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=TEXT_COLOR).pack(anchor="w", padx=20, pady=(15, 5))
        f_dest = tk.Frame(self.left_col, bg=PANEL_COLOR)
        f_dest.pack(fill="x", padx=20)
        self.ent_dest = tk.Entry(f_dest, font=FONT_BODY, bg=BG_COLOR, fg=TEXT_COLOR, bd=1, relief="flat")
        self.ent_dest.pack(side="left", fill="x", expand=True, ipady=6)
        ModernButton(f_dest, text="Browse", bg=BORDER_COLOR, command=self.browse_dest).pack(side="right", padx=(5, 0))
        
        # Run rules configuration
        rules_frame = tk.Frame(self.left_col, bg=PANEL_COLOR)
        rules_frame.pack(fill="x", padx=20, pady=20)
        
        # Copy vs Move mode selector
        tk.Label(rules_frame, text="File Mode:", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=TEXT_COLOR).grid(row=0, column=0, sticky="w", pady=5)
        self.mode_var = tk.StringVar(value="Copy")
        r_copy = tk.Radiobutton(rules_frame, text="Copy (Keep Originals)", variable=self.mode_var, value="Copy", font=FONT_BODY, bg=PANEL_COLOR, fg=TEXT_COLOR, activebackground=PANEL_COLOR, activeforeground=TEXT_COLOR, selectcolor=BG_COLOR)
        r_move = tk.Radiobutton(rules_frame, text="Move (In-place sort)", variable=self.mode_var, value="Move", font=FONT_BODY, bg=PANEL_COLOR, fg=TEXT_COLOR, activebackground=PANEL_COLOR, activeforeground=TEXT_COLOR, selectcolor=BG_COLOR)
        r_copy.grid(row=0, column=1, sticky="w", padx=10)
        r_move.grid(row=0, column=2, sticky="w", padx=10)
        
        # Confidence threshold slider
        tk.Label(rules_frame, text="Confidence Threshold:", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=TEXT_COLOR).grid(row=1, column=0, sticky="w", pady=15)
        self.threshold_var = tk.IntVar(value=40)
        self.slider = tk.Scale(rules_frame, from_=0, to=100, orient="horizontal", variable=self.threshold_var, font=FONT_BODY, bg=PANEL_COLOR, fg=TEXT_COLOR, highlightthickness=0, troughcolor=BG_COLOR, activebackground=ACCENT_PURPLE)
        self.slider.grid(row=1, column=1, columnspan=2, sticky="ew", padx=10)
        
        # Separator
        tk.Frame(self.left_col, bg=BORDER_COLOR, height=1).pack(fill="x", padx=20, pady=10)
        
        # Processing Progress Section
        self.lbl_progress = tk.Label(self.left_col, text="Status: Ready to organize", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=TEXT_MUTED)
        self.lbl_progress.pack(anchor="w", padx=20, pady=5)
        self.bar = ttk.Progressbar(self.left_col, orient="horizontal", mode="determinate")
        self.bar.pack(fill="x", padx=20, pady=5)
        
        # Speed & ETA banner
        self.lbl_metrics = tk.Label(self.left_col, text="Queue: 0/0  |  Speed: 0.0 img/sec  |  ETA: --:--", font=FONT_BODY, bg=PANEL_COLOR, fg=TEXT_COLOR)
        self.lbl_metrics.pack(anchor="w", padx=20, pady=5)
        
        # Run Controls Group Frame
        self.ctl_frame = tk.Frame(self.left_col, bg=PANEL_COLOR)
        self.ctl_frame.pack(fill="x", padx=20, pady=20)
        
        self.btn_start = ModernButton(self.ctl_frame, text="🚀  START BATCH PROCESS", bg=ACCENT_PURPLE, fg="#ffffff", active_bg="#8b5cf6", command=self.start_processing)
        self.btn_start.pack(side="left", fill="x", expand=True, padx=(0, 5))
        
        self.btn_pause = ModernButton(self.ctl_frame, text="⏸️  Pause", bg=BORDER_COLOR, command=self.toggle_pause)
        self.btn_pause.pack(side="left", padx=5)
        self.btn_pause.config(state="disabled")
        
        self.btn_stop = ModernButton(self.ctl_frame, text="🛑  Stop", bg=ACCENT_RED, command=self.stop_processing)
        self.btn_stop.pack(side="right", padx=(5, 0))
        self.btn_stop.config(state="disabled")

        # RIGHT COLUMN - Logs Terminal & Stats Charts
        self.right_col = tk.Frame(self.panel, bg=BG_COLOR)
        self.right_col.pack(side="right", fill="both", expand=True, padx=10, pady=5)
        
        # Statistics Dashboard Canvas (dynamic bar charts)
        self.stats_card = tk.Frame(self.right_col, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        self.stats_card.pack(fill="both", expand=True, pady=(0, 10))
        
        tk.Label(self.stats_card, text="CLASSIFICATION RATIO", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=ACCENT_CYAN).pack(pady=10)
        self.stats_canvas = tk.Canvas(self.stats_card, bg=PANEL_COLOR, highlightthickness=0)
        self.stats_canvas.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        self.stats_canvas.bind("<Configure>", self.draw_stats_chart)
        
        # Console Logs Card
        log_card = tk.Frame(self.right_col, bg=PANEL_COLOR, bd=1, relief="solid", highlightbackground=BORDER_COLOR)
        log_card.pack(fill="both", expand=True, pady=(10, 0))
        
        tk.Label(log_card, text="REAL-TIME OPERATIONS LOG", font=FONT_SUBHEADING, bg=PANEL_COLOR, fg=ACCENT_PURPLE).pack(pady=5)
        
        self.log_text = tk.Text(log_card, bg=BG_COLOR, fg=TEXT_COLOR, font=FONT_CONSOLE, wrap="word", bd=0, relief="flat", insertbackground=TEXT_COLOR)
        self.log_text.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        
        log_scroll = ttk.Scrollbar(log_card, command=self.log_text.yview)
        log_scroll.pack(side="right", fill="y")
        self.log_text.config(yscrollcommand=log_scroll.set)
        
        # Bottom Navigation
        footer = tk.Frame(self, bg=BG_COLOR)
        footer.pack(fill="x", side="bottom", pady=15)
        ModernButton(footer, text="↩️  Return to Dashboard", command=self.back_to_dashboard).pack(side="left", padx=50)

        # Dictionary to store category counts
        self.counts = {cat: 0 for cat in CATEGORIES}

    def browse_src(self):
        path = filedialog.askdirectory()
        if path:
            self.ent_src.delete(0, tk.END)
            self.ent_src.insert(0, path)

    def browse_dest(self):
        path = filedialog.askdirectory()
        if path:
            self.ent_dest.delete(0, tk.END)
            self.ent_dest.insert(0, path)

    def append_log(self, message):
        """Append log message thread-safely."""
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, f"[{time.strftime('%H:%M:%S')}] {message}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")

    def back_to_dashboard(self):
        if self.processing:
            if not messagebox.askyesno("Exit Process", "A batch organization is active. Do you want to cancel it and exit?"):
                return
            self.stop_processing()
        self.controller.show_frame("DashboardPage")

    def on_show(self):
        # Only populate directory defaults if fields are empty
        if not self.ent_src.get().strip():
            doc_src = os.path.join(os.path.expanduser("~"), "Pictures")
            if os.path.exists(doc_src):
                self.ent_src.insert(0, doc_src)
                
        # Populate log_text from controller's log list to show model loading logs
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", tk.END)
        for log in self.controller.init_logs:
            self.log_text.insert(tk.END, f"[{time.strftime('%H:%M:%S')}] {log}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")
        
        self.reset_metrics()
        self.draw_stats_chart()

    def reset_metrics(self):
        self.counts = {cat: 0 for cat in CATEGORIES}
        self.bar.config(value=0)
        if self.controller.model_loaded:
            self.lbl_progress.config(text="Status: Ready to organize", fg=TEXT_MUTED)
        else:
            self.lbl_progress.config(text="Status: AI Engine is initializing...", fg=ACCENT_CYAN)
        self.lbl_metrics.config(text="Queue: 0/0  |  Speed: 0.0 img/sec  |  ETA: --:--")

    def draw_stats_chart(self, event=None):
        self.stats_canvas.delete("all")
        w = self.stats_canvas.winfo_width()
        h = self.stats_canvas.winfo_height()
        if w <= 1 or h <= 1:
            return
            
        # Draw categories counts as colored vertical bars
        categories = CATEGORIES
        max_count = max(self.counts.values()) if max(self.counts.values()) > 0 else 10
        
        bar_count = len(categories)
        padding_x = 40
        spacing = 20
        total_spacings = spacing * (bar_count - 1)
        bar_w = (w - (padding_x * 2) - total_spacings) // bar_count
        
        graph_h = h - 60 # Leave space for labels
        
        # Palette for bars
        colors = ["#38bdf8", "#10b981", "#fb7185", "#f59e0b", "#a855f7", "#64748b"]
        
        for i, cat in enumerate(categories):
            count = self.counts[cat]
            cx_x1 = padding_x + i * (bar_w + spacing)
            cx_x2 = cx_x1 + bar_w
            
            # Scale height
            bar_h = int((count / max_count) * (graph_h - 20))
            cx_y2 = h - 35
            cx_y1 = cx_y2 - bar_h
            
            # Draw bar rectangle
            draw_rounded_rect(self.stats_canvas, cx_x1, cx_y1, cx_x2, cx_y2, radius=4, fill=colors[i % len(colors)])
            
            # Label
            self.stats_canvas.create_text(cx_x1 + (bar_w//2), h - 20, text=cat[:10], fill=TEXT_COLOR, font=("Segoe UI", 8), justify="center")
            # Count number on top
            self.stats_canvas.create_text(cx_x1 + (bar_w//2), cx_y1 - 10, text=str(count), fill=ACCENT_CYAN, font=("Segoe UI", 9, "bold"))

    def start_processing(self):
        if self.processing:
            return
            
        src = self.ent_src.get().strip()
        dest = self.ent_dest.get().strip()
        
        if not src or not dest:
            messagebox.showwarning("Directories Required", "Please specify both source and destination folders.")
            return
            
        if not os.path.exists(src):
            messagebox.showerror("Error", "Source directory path does not exist.")
            return
            
        if not self.controller.model_loaded:
            messagebox.showwarning("Engine Loading", "Neural Network Engine is still initializing. Please wait.")
            return
            
        # Reset stats
        self.reset_metrics()
        self.draw_stats_chart()
        
        # Unlock thread flags
        self.processing = True
        self.paused = False
        self.stop_requested = False
        
        self.btn_start.config(state="disabled", bg=PANEL_COLOR)
        self.btn_pause.config(state="normal", text="⏸️  Pause")
        self.btn_stop.config(state="normal")
        self.lbl_progress.config(text="Status: Scanning source directory...", fg=ACCENT_CYAN)
        
        # Launch disk classification logic on a separate background thread
        threading.Thread(target=self.batch_thread_loop, args=(src, dest), daemon=True).start()

    def toggle_pause(self):
        if not self.processing:
            return
        if self.paused:
            self.paused = False
            self.btn_pause.config(text="⏸️  Pause", bg=BORDER_COLOR)
            self.lbl_progress.config(text="Status: Organizing images...", fg=ACCENT_CYAN)
            self.append_log("Batch process resumed.")
        else:
            self.paused = True
            self.btn_pause.config(text="▶️  Resume", bg=ACCENT_GREEN)
            self.lbl_progress.config(text="Status: Paused", fg=ACCENT_PURPLE)
            self.append_log("Batch process paused by user.")

    def stop_processing(self):
        if not self.processing:
            return
        if messagebox.askyesno("Cancel Process", "Are you sure you want to stop the current batch organization?"):
            self.stop_requested = True
            self.append_log("Termination request sent to processing thread...")

    def batch_thread_loop(self, src_dir, dest_dir):
        # 1. Scan directory for images
        extensions = (".jpg", ".jpeg", ".png", ".webp")
        all_files = []
        try:
            for root, _, files in os.walk(src_dir):
                for f in files:
                    if f.lower().endswith(extensions):
                        # Prevent scanning files inside the destination directory if it is a subfolder of source
                        full_path = os.path.join(root, f)
                        if not full_path.startswith(dest_dir):
                            all_files.append(full_path)
        except Exception as e:
            self.controller.safe_gui_call(self.on_thread_error, f"Failed scanning folder: {e}")
            return
            
        total_images = len(all_files)
        self.controller.safe_gui_call(self.append_log, f"Scanned folder: Found {total_images} target images.")
        
        if total_images == 0:
            self.controller.safe_gui_call(self.on_thread_complete, 0, "No supported images found to organize.")
            return
            
        # Initialize output folder paths
        for cat in CATEGORIES:
            cat_dir = os.path.join(dest_dir, cat)
            if not os.path.exists(cat_dir):
                try:
                    os.makedirs(cat_dir)
                except Exception as e:
                    self.controller.safe_gui_call(self.on_thread_error, f"Failed creating subfolders: {e}")
                    return
                    
        self.controller.safe_gui_call(self.bar.config, maximum=total_images)
        self.controller.safe_gui_call(self.lbl_progress.config, text="Status: Organizing images...", fg=ACCENT_CYAN)
        
        processed_count = 0
        success_count = 0
        start_time = time.time()
        
        mode = self.mode_var.get()       # "Copy" or "Move"
        threshold = self.threshold_var.get() / 100.0
        
        for file_path in all_files:
            # Check for Stop request
            if self.stop_requested:
                self.controller.safe_gui_call(self.append_log, "Process aborted by user.")
                break
                
            # Check for Pause state
            while self.paused:
                if self.stop_requested:
                    break
                time.sleep(0.2)
                
            if self.stop_requested:
                break
                
            # Classify file
            filename = os.path.basename(file_path)
            self.controller.safe_gui_call(self.append_log, f"Classifying: {filename}...")
            
            try:
                # Run classification
                label, conf, _ = self.controller.classifier.predict(file_path)
                
                # Check confidence limit rules
                final_label = label
                if conf < threshold:
                    final_label = 'Unclassified'
                    self.controller.safe_gui_call(self.append_log, f" -> Match confidence ({conf * 100:.1f}%) under threshold. Sorting to Unclassified.")
                else:
                    self.controller.safe_gui_call(self.append_log, f" -> Match: {label} ({conf * 100:.1f}%). Sorting to {final_label}/.")
                    
                # Write file natively
                target_folder = os.path.join(dest_dir, final_label)
                target_path = os.path.join(target_folder, filename)
                
                # Deduplicate name if file already exists in destination
                base, ext = os.path.splitext(filename)
                counter = 1
                while os.path.exists(target_path):
                    target_path = os.path.join(target_folder, f"{base}_{counter}{ext}")
                    counter += 1
                
                if mode == "Move":
                    shutil.move(file_path, target_path)
                else:
                    shutil.copy2(file_path, target_path)
                    
                success_count += 1
                
                # Update statistics counts
                self.counts[final_label] += 1
                
            except Exception as e:
                self.controller.safe_gui_call(self.append_log, f" -> Error organizing {filename}: {e}")
                self.counts['Unclassified'] += 1
                
            processed_count += 1
            
            # Compute speed and ETA metrics
            elapsed = time.time() - start_time
            speed = processed_count / elapsed if elapsed > 0 else 0.0
            remaining = total_images - processed_count
            eta_sec = remaining / speed if speed > 0 else 0
            
            # Format ETA
            if eta_sec > 3600:
                eta_str = time.strftime('%H:%M:%S', time.gmtime(eta_sec))
            else:
                eta_str = time.strftime('%M:%S', time.gmtime(eta_sec))
                
            # Update GUI progress states
            self.controller.safe_gui_call(
                self.update_gui_progress, processed_count, total_images, speed, eta_str
            )
            
        self.controller.safe_gui_call(self.on_thread_complete, success_count, "Batch process finished.")

    def update_gui_progress(self, current, total, speed, eta_str):
        self.bar.config(value=current)
        self.lbl_metrics.config(text=f"Queue: {current}/{total}  |  Speed: {speed:.1f} img/sec  |  ETA: {eta_str}")
        self.draw_stats_chart()

    def on_thread_complete(self, count, message):
        self.processing = False
        self.btn_start.config(state="normal", bg=ACCENT_PURPLE)
        self.btn_pause.config(state="disabled", text="⏸️  Pause", bg=BORDER_COLOR)
        self.btn_stop.config(state="disabled")
        
        self.lbl_progress.config(text="Status: Completed!", fg=ACCENT_GREEN)
        self.append_log(f"Process complete: Successfully organized {count} images.")
        messagebox.showinfo("Success", f"Batch organization complete!\nSuccessfully sorted {count} files.")

    def on_thread_error(self, error):
        self.processing = False
        self.btn_start.config(state="normal", bg=ACCENT_PURPLE)
        self.btn_pause.config(state="disabled", text="⏸️  Pause", bg=BORDER_COLOR)
        self.btn_stop.config(state="disabled")
        
        self.lbl_progress.config(text="Status: Failed", fg=ACCENT_RED)
        self.append_log(f"Fatal error encountered: {error}")
        messagebox.showerror("Error", f"A fatal error occurred during the process:\n{error}")

# ==========================================
# APP LAUNCHER
# ==========================================
if __name__ == "__main__":
    # Custom high-dpi scaling support for Windows OS
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except:
        pass
        
    app = SportsImageClassifierApp()
    app.mainloop()
