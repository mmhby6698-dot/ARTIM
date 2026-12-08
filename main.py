import tkinter as tk

from god_mode.interface import ArtimGUI


def main():
    root = tk.Tk()
    ArtimGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
