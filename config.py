# Config file for Sports Event Image Organizer

# Styling Constants (Dark Mode Theme)
BG_COLOR = "#0c0f1d"         # Very deep blue-black
PANEL_COLOR = "#161b33"      # Deep navy panel
BORDER_COLOR = "#232b54"     # Border blue
TEXT_COLOR = "#e2e8f0"       # Off-white
TEXT_MUTED = "#707ea5"       # Muted grey-blue
ACCENT_CYAN = "#00f0ff"      # Neon cyan highlight
ACCENT_PURPLE = "#a855f7"    # Neon purple highlight
ACCENT_GREEN = "#10b981"     # Success green
ACCENT_RED = "#ef4444"       # Error red

# Fonts
FONT_TITLE = ("Segoe UI", 26, "bold")
FONT_HEADING = ("Segoe UI", 16, "bold")
FONT_SUBHEADING = ("Segoe UI", 12, "bold")
FONT_BODY = ("Segoe UI", 10)
FONT_MUTED_BODY = ("Segoe UI", 10, "italic")
FONT_CONSOLE = ("Consolas", 9)

# Sports Classification Configuration
# Map ImageNet classes to our target sports categories
SPORTS_MAPPING = {
    # Football
    'soccer_ball': 'Football',
    'football': 'Football',
    
    # Basketball
    'basketball': 'Basketball',
    
    # Volleyball
    'volleyball': 'Volleyball',
    
    # Tennis
    'tennis_ball': 'Tennis',
    'racket': 'Tennis',
    'racquet': 'Tennis',
    
    # Cricket
    'cricket_ball': 'Cricket',
    'baseball_bat': 'Cricket', # Baseball bat is highly similar to cricket bat in ImageNet
    'cricket': 'Cricket'       # Fallback (note: ImageNet 'cricket' class is the insect, but we handle it gracefully)
}

# Supported categories for display
CATEGORIES = ['Cricket', 'Football', 'Basketball', 'Volleyball', 'Tennis', 'Unclassified']
