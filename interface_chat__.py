import customtkinter as ctk
from tkinter import Canvas

from rag_system import RAGConfig, RAGSystem


# Настройка внешнего вида
ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")

class ChatApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # --- Инициализация RAG-системы ---
        config = RAGConfig()
        self.rag = RAGSystem(config)

        self.title("ИИ Ассистент")
        self.geometry("1200x700")
        self.minsize(800, 600)

        # Данные
        self.chats = {}
        self.current_chat_id = None
        self.chat_counter = 1

        # Сетка: левая панель — 25%, правая — 75%
        self.grid_columnconfigure(0, weight=1)   # Левая часть — 25%
        self.grid_columnconfigure(1, weight=3)   # Правая — 75%
        self.grid_rowconfigure(0, weight=1)

        # --- ЛЕВАЯ ПАНЕЛЬ: Чаты (25%) ---
        self.sidebar = ctk.CTkFrame(self, fg_color="#e0e0e0", corner_radius=12)
        self.sidebar.grid(row=0, column=0, sticky="nswe", padx=10, pady=10)
        self.sidebar.grid_rowconfigure(1, weight=1)
        self.sidebar.grid_columnconfigure(0, weight=1)

        self.title_label = ctk.CTkLabel(
            self.sidebar,
            text="Чаты",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="black"
        )
        self.title_label.pack(pady=(15, 10))

        self.new_chat_btn = ctk.CTkButton(
            self.sidebar,
            text="➕ Новый чат",
            command=self.new_chat,
            fg_color="#4a90e2",
            hover_color="#3a7bc8",
            font=ctk.CTkFont(size=14),
            corner_radius=12,
            height=45
        )
        self.new_chat_btn.pack(pady=10, padx=15, fill="x")

        # Список чатов
        self.chat_listbox = ctk.CTkTextbox(
            self.sidebar,
            wrap="word",
            font=ctk.CTkFont(size=14),
            fg_color="#f0f0f0",
            text_color="black",
            corner_radius=10,
            activate_scrollbars=True
        )
        self.chat_listbox.pack(fill="both", expand=True, padx=15, pady=5)
        self.chat_listbox.bind("<Button-1>", self.on_chat_click)

        # --- ПРАВАЯ ПАНЕЛЬ: Чат (75%) ---
        self.chat_frame = ctk.CTkFrame(self, fg_color="#f7f7f7")
        self.chat_frame.grid(row=0, column=1, sticky="nswe", padx=(0, 10), pady=10)
        self.chat_frame.grid_rowconfigure(1, weight=1)
        self.chat_frame.grid_columnconfigure(0, weight=1)

        # Canvas + Scrollbar
        self.canvas = Canvas(self.chat_frame, bg="#f7f7f7", highlightthickness=0)
        self.scrollbar = ctk.CTkScrollbar(self.chat_frame, orientation="vertical", command=self.canvas.yview)
        self.scrollable_frame = ctk.CTkFrame(self.canvas, fg_color="#f7f7f7")

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas_frame = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw", width=800)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.grid(row=1, column=0, sticky="nsew", padx=(10, 0), pady=10)
        self.scrollbar.grid(row=1, column=1, sticky="ns", pady=10)

        self.canvas.bind("<Configure>", self.on_canvas_resize)

        # Поле ввода
        self.input_frame = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
        self.input_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=15, pady=(0, 15))
        self.input_frame.grid_columnconfigure(0, weight=1)

        self.entry = ctk.CTkEntry(
            self.input_frame,
            placeholder_text="Введите сообщение...",
            font=ctk.CTkFont(size=16),
            height=50,
            corner_radius=25
        )
        self.entry.grid(row=0, column=0, sticky="ew", padx=(0, 10))

        self.send_button = ctk.CTkButton(
            self.input_frame,
            text="↑",
            command=self.send_message,
            width=50,
            height=50,
            corner_radius=25,
            fg_color="#4a90e2",
            hover_color="#3a7bc8",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.send_button.grid(row=0, column=1)

        self.entry.bind("<Return>", self.send_message)

        # === ВАЖНО: Все методы объявлены — теперь можно вызывать new_chat() ===
        for _ in range(3):
            self.new_chat()

        # Выбираем первый чат
        content = self.chat_listbox.get("1.0", "end-1c").strip()
        if content:
            first_line = content.splitlines()[0].strip()
            self.select_chat(first_line)

        self.entry.focus()

    def on_canvas_resize(self, event):
        self.canvas.itemconfig(self.canvas_frame, width=event.width - 20)

    def on_chat_click(self, event):
        index = self.chat_listbox.index(f"@{event.x},{event.y}")
        line_start = f"{index} linestart"
        line_end = f"{index} lineend"
        chat_name = self.chat_listbox.get(line_start, line_end).strip()
        if chat_name:
            self.select_chat(chat_name)

    def new_chat(self):
        chat_name = f"Чат {self.chat_counter}"
        self.chats[chat_name] = []
        self.chat_listbox.insert("end", "       " + chat_name + "\n\n")
        self.chat_counter += 1

    def select_chat(self, chat_name):
        self.current_chat_id = chat_name
        self.clear_chat_display()
        messages = self.chats.get(self.current_chat_id, [])
        for sender, msg in messages:
            self.add_message_to_display(msg, sender)
        self.canvas.yview_moveto(1.0)

    def clear_chat_display(self):
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()

    def add_message_to_display(self, text, sender):
        frame = ctk.CTkFrame(self.scrollable_frame, fg_color="transparent")
        frame.pack(fill="x", padx=30, pady=10)

        if sender == "bot":
            # Фрейм для бота (иконка + пузырь)
            bot_frame = ctk.CTkFrame(frame, fg_color="transparent")
            bot_frame.pack(fill="x", padx=30, pady=10)

            # Иконка слева
            icon = ctk.CTkLabel(
                bot_frame,
                text="🤖",
                font=ctk.CTkFont(size=36),
                width=50,
                height=50,
                corner_radius=25,
                fg_color="transparent"
            )
            icon.pack(side="left", padx=(0, 15))

            # Белый пузырь
            bubble = ctk.CTkLabel(
                bot_frame,
                text=text,
                font=ctk.CTkFont(family="Segoe UI", size=16),
                text_color="black",
                fg_color="white",
                bg_color="transparent",
                width=500,
                wraplength=480,
                justify="left",
                padx=20,
                pady=16,
                corner_radius=20

            )
            bubble.pack(side="left", anchor="w")

        else:
            # Фрейм для пользователя (иконка + пузырь)
            user_frame = ctk.CTkFrame(frame, fg_color="transparent")
            user_frame.pack(fill="x", padx=30, pady=10)

            # Сначала — иконка (будет крайней справа)
            icon = ctk.CTkLabel(
                user_frame,
                text="👤",
                font=ctk.CTkFont(size=36),
                width=50,
                height=50,
                corner_radius=25,
                fg_color="transparent"
            )
            icon.pack(side="right", padx=(0, 0))  # самая правая

            # Потом — пузырь (будет слева от иконки)
            bubble = ctk.CTkLabel(
                user_frame,
                text=text,
                font=ctk.CTkFont(family="Segoe UI", size=16),
                text_color="black",
                fg_color="#e0f0ff",
                bg_color="transparent",
                width=500,
                wraplength=480,
                justify="left",
                padx=20,
                pady=16,
                corner_radius=20
            )
            bubble.pack(side="right", anchor="e", padx=(0, 15))  # слева от иконки


    def send_message(self, event=None):
        if not self.current_chat_id:
            return
        user_input = self.entry.get().strip()
        if not user_input:
            return

        # Добавим сообщение пользователя
        self.chats[self.current_chat_id].append(("user", user_input))
        self.add_message_to_display(user_input, "user")

        # Получим ответ от RAG
        self.entry.delete(0, "end")
        self.canvas.after(100, lambda: self.canvas.yview_moveto(1.0))

        self.after(100, lambda: self.generate_bot_response(user_input))

    def generate_bot_response(self, user_input):
        try:
            response = self.rag.process_query(user_input)
            bot_response = response["answer"]
        except Exception as e:
            bot_response = f"⚠️ Ошибка при обработке запроса: {str(e)}"

        self.chats[self.current_chat_id].append(("bot", bot_response))
        self.add_message_to_display(bot_response, "bot")
        self.canvas.after(100, lambda: self.canvas.yview_moveto(1.0))




# --- Запуск ---
if __name__ == "__main__":
    app = ChatApp()
    app.mainloop()