import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PIPELINE_PATH = Path(__file__).with_name("pipeline_reworking.py")

class PipelineApp:
    def __init__(self, root):
        self.root = root
        self.root.title("VR Mask Pipeline")
        self.root.geometry("900x780")
        self.root.minsize(760, 620)
        self.process = None
        self.log_queue = queue.Queue()

        self.input_var = tk.StringVar()
        self.output_dir_var = tk.StringVar()
        self.overlay_mask_var = tk.StringVar()
        self.prompt_var = tk.StringVar(value="agirl")
        self.matanyone_height_var = tk.StringVar(value="1024")
        self.sam3_height_var = tk.StringVar(value="1024")
        self.num_tracked_objects_var = tk.StringVar(value="1")
        self.segment_length_var = tk.StringVar(value="1")
        self.segment_frames_var = tk.StringVar()
        self.ma_correction_frames_var = tk.StringVar(value="30")
        self.ma_correction_mode_var = tk.StringVar(value="reset")
        self.ma_correction_sam_weight_var = tk.StringVar(value="0.7")
        self.debug_var = tk.StringVar()
        self.ignore_top_var = tk.StringVar(value="0.1")
        self.ignore_bottom_var = tk.StringVar(value="0.1")
        self.ignore_left_var = tk.StringVar(value="0.1")
        self.ignore_right_var = tk.StringVar(value="0.1")
        self.overlay_color_var = tk.StringVar(value="0x00ff00")
        self.erode_var = tk.StringVar(value="0")
        self.dilate_var = tk.StringVar(value="0")
        self.add_box_var = tk.BooleanVar(value=False)
        self.sub_box_var = tk.BooleanVar(value=False)
        self.show_plots_var = tk.BooleanVar(value=False)
        self.sbs_var = tk.BooleanVar(value=False)
        self.sam3_sbs_var = tk.BooleanVar(value=False)
        self.alpha_erode_var = tk.StringVar(value="0")
        self.alpha_blur_var = tk.StringVar(value="0.0")
        self.alpha_contrast_var = tk.StringVar(value="1.0")
        self.alpha_gamma_var = tk.StringVar(value="1.0")
        self.crop_matanyone_var = tk.BooleanVar(value=False)
        self.fisheye180_var = tk.BooleanVar(value=False)
        self.keyframe_segments_var = tk.BooleanVar(value=False)
        self.operation_var = tk.StringVar(value="overlay")
        self.command_var = tk.StringVar()

        outer = ttk.Frame(root, padding=10)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="VR Mask Pipeline", font=("Arial", 14, "bold")).pack(anchor="w")

        canvas_frame = ttk.Frame(outer)
        canvas_frame.pack(fill="both", expand=True, pady=(8, 0))
        canvas = tk.Canvas(canvas_frame, highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        self.form_frame = ttk.Frame(canvas, padding=(0, 0, 12, 0))
        self.form_window = canvas.create_window((0, 0), window=self.form_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.form_frame.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(self.form_window, width=e.width))
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))

        self._build_form()

        command_frame = ttk.LabelFrame(outer, text="Command", padding=5)
        command_frame.pack(fill="x", pady=(8, 5))
        ttk.Entry(command_frame, textvariable=self.command_var, state="readonly").pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(command_frame, text="Copy", command=self.copy_command, width=8).pack(
            side="left", padx=(5, 0)
        )

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x")
        self.start_button = ttk.Button(buttons, text="Start Processing", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=5)

        log_frame = ttk.LabelFrame(outer, text="Log", padding=5)
        log_frame.pack(fill="both", expand=True, pady=(8, 0))
        self.log_text = tk.Text(log_frame, height=9, state="disabled", wrap="word")
        log_scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scrollbar.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scrollbar.pack(side="right", fill="y")

        self._track_changes()
        self.root.after(100, self.drain_log)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_form(self):
        input_group = ttk.LabelFrame(self.form_frame, text="Input", padding=8)
        input_group.pack(fill="x", pady=4)
        self._path_row(
            input_group,
            "Video or folder:",
            self.input_var,
            file_kind="video",
            allow_directory=True,
        )

        operation_group = ttk.LabelFrame(self.form_frame, text="Output Mode", padding=8)
        operation_group.pack(fill="x", pady=4)
        output_dir_row = ttk.Frame(operation_group)
        output_dir_row.pack(fill="x", pady=(0, 4))
        ttk.Label(
            output_dir_row,
            text="Final video directory (optional):",
            width=28,
            anchor="w",
        ).pack(side="left")
        ttk.Entry(output_dir_row, textvariable=self.output_dir_var).pack(
            side="left", fill="x", expand=True, padx=4
        )
        ttk.Button(
            output_dir_row,
            text="Browse Dir...",
            command=lambda: self.browse_directory(self.output_dir_var),
        ).pack(side="left")
        operations = (
            ("Generate overlay video", "overlay"),
            ("Generate alpha-packed video", "alpha"),
            ("Generate alpha-packed and overlay videos", "all"),
            ("Composite an existing mask", "overlay-mask"),
            ("Pack existing video and mask files", "alpha-packer"),
        )
        for text, value in operations:
            ttk.Radiobutton(
                operation_group,
                text=text,
                variable=self.operation_var,
                value=value,
                command=self.update_command,
            ).pack(anchor="w")
        self._path_row(
            operation_group,
            "Existing mask:",
            self.overlay_mask_var,
            file_kind="video",
            allow_directory=False,
        )
        self._entry_row(operation_group, "Overlay color:", self.overlay_color_var, width=14)
        ttk.Checkbutton(
            operation_group,
            text="Convert to SBS fisheye 180",
            variable=self.fisheye180_var,
            command=self.update_command,
        ).pack(anchor="w", pady=(5, 0))

        model_group = ttk.LabelFrame(self.form_frame, text="Model and Segmentation", padding=8)
        model_group.pack(fill="x", pady=4)
        model_row = ttk.Frame(model_group)
        model_row.pack(fill="x", pady=2)
        self._label_entry(model_row, "Prompt:", self.prompt_var, 24)
        self._label_entry(model_row, "MatAnyone2 height:", self.matanyone_height_var, 8)
        self._label_entry(model_row, "SAM3.1 height:", self.sam3_height_var, 8)
        self._label_entry(model_row, "Tracked objects:", self.num_tracked_objects_var, 5)

        segment_row = ttk.Frame(model_group)
        segment_row.pack(fill="x", pady=2)
        self._label_entry(segment_row, "Segment seconds:", self.segment_length_var, 8)
        self._label_entry(segment_row, "Segment frames (optional):", self.segment_frames_var, 8)
        self._label_entry(segment_row, "MatAnyone correction frames:", self.ma_correction_frames_var, 8)
        self._label_entry(segment_row, "Debug seconds (optional):", self.debug_var, 8)
        correction_row = ttk.Frame(model_group)
        correction_row.pack(fill="x", pady=2)
        ttk.Label(correction_row, text="Correction mode:", anchor="w").pack(side="left")
        ttk.Combobox(
            correction_row,
            textvariable=self.ma_correction_mode_var,
            values=(
                "reset",
                "retain-memory",
                "blend",
                "repredict",
                "refine-edge",
                "reset-refine-edge",
            ),
            state="readonly",
            width=20,
        ).pack(side="left", padx=4)
        self._label_entry(
            correction_row,
            "SAM3 correction weight:",
            self.ma_correction_sam_weight_var,
            8,
        )
        ttk.Checkbutton(
            model_group,
            text="Split on keyframes (overrides segment seconds/frames)",
            variable=self.keyframe_segments_var,
            command=self.update_command,
        ).pack(anchor="w", pady=(4, 0))

        refinement_row = ttk.Frame(model_group)
        refinement_row.pack(fill="x", pady=(5, 2))
        self._label_entry(refinement_row, "MatAnyone erode:", self.erode_var, 8)
        self._label_entry(refinement_row, "MatAnyone dilate:", self.dilate_var, 8)
        ttk.Checkbutton(
            refinement_row,
            text="Add broad positive box",
            variable=self.add_box_var,
            command=self.update_command,
        ).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(
            refinement_row,
            text="Add lower negative box",
            variable=self.sub_box_var,
            command=self.update_command,
        ).pack(side="left")
        ttk.Checkbutton(
            model_group,
            text="Show SAM3 mask plots",
            variable=self.show_plots_var,
            command=self.update_command,
        ).pack(anchor="w")

        sbs_group = ttk.Frame(model_group)
        sbs_group.pack(fill="x", pady=(5, 0))
        ttk.Checkbutton(
            sbs_group,
            text="Full SBS: one SAM3 seed and one MatAnyone pass",
            variable=self.sbs_var,
            command=self._select_full_sbs,
        ).pack(anchor="w")
        ttk.Checkbutton(
            sbs_group,
            text="Combined SAM3 seed, then separate per-eye MatAnyone passes",
            variable=self.sam3_sbs_var,
            command=self._select_sam3_sbs,
        ).pack(anchor="w")

        ignore_group = ttk.LabelFrame(self.form_frame, text="Ignored Regions", padding=8)
        ignore_group.pack(fill="x", pady=4)
        ignore_row = ttk.Frame(ignore_group)
        ignore_row.pack(fill="x")
        self._label_entry(ignore_row, "Top fraction (0-1):", self.ignore_top_var, 8)
        self._label_entry(ignore_row, "Bottom fraction (0-1):", self.ignore_bottom_var, 8)
        self._label_entry(ignore_row, "Left fraction (0-1):", self.ignore_left_var, 8)
        self._label_entry(ignore_row, "Right fraction (0-1):", self.ignore_right_var, 8)
        ttk.Checkbutton(
            ignore_group,
            text="Crop MatAnyone processing to the non-ignored area",
            variable=self.crop_matanyone_var,
            command=self.update_command,
        ).pack(anchor="w", pady=(4, 0))

        alpha_group = ttk.LabelFrame(self.form_frame, text="Alpha Matte Shaping", padding=8)
        alpha_group.pack(fill="x", pady=4)
        alpha_row = ttk.Frame(alpha_group)
        alpha_row.pack(fill="x", pady=2)
        self._label_entry(alpha_row, "Erode:", self.alpha_erode_var, 8)
        self._label_entry(alpha_row, "Blur:", self.alpha_blur_var, 8)
        self._label_entry(alpha_row, "Contrast:", self.alpha_contrast_var, 8)
        self._label_entry(alpha_row, "Gamma:", self.alpha_gamma_var, 8)

    @staticmethod
    def _label_entry(parent, label, variable, width):
        ttk.Label(parent, text=label).pack(side="left", padx=(0, 4))
        ttk.Entry(parent, textvariable=variable, width=width).pack(side="left", padx=(0, 14))

    def _select_full_sbs(self):
        if self.sbs_var.get():
            self.sam3_sbs_var.set(False)
            if self.num_tracked_objects_var.get().strip() == "1":
                self.num_tracked_objects_var.set("2")
        elif not self.sam3_sbs_var.get() and self.num_tracked_objects_var.get().strip() == "2":
            self.num_tracked_objects_var.set("1")
        self.update_command()

    def _select_sam3_sbs(self):
        if self.sam3_sbs_var.get():
            self.sbs_var.set(False)
            if self.num_tracked_objects_var.get().strip() == "1":
                self.num_tracked_objects_var.set("2")
        elif not self.sbs_var.get() and self.num_tracked_objects_var.get().strip() == "2":
            self.num_tracked_objects_var.set("1")
        self.update_command()

    def _entry_row(self, parent, label, variable, width):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        self._label_entry(row, label, variable, width)

    def _path_row(self, parent, label, variable, file_kind, allow_directory):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=18, anchor="w").pack(side="left")
        ttk.Entry(row, textvariable=variable).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(
            row,
            text="Browse File...",
            command=lambda: self.browse_file(variable, file_kind),
        ).pack(side="left")
        if allow_directory:
            ttk.Button(
                row,
                text="Browse Dir...",
                command=lambda: self.browse_directory(variable),
            ).pack(side="left", padx=(4, 0))

    @staticmethod
    def browse_file(variable, kind):
        if kind == "video":
            file_types = (
                ("Video files", "*.mp4 *.mkv *.mov *.avi *.webm"),
                ("All files", "*.*"),
            )
        else:
            file_types = (("All files", "*.*"),)
        path = filedialog.askopenfilename(filetypes=file_types)
        if path:
            variable.set(path)

    @staticmethod
    def browse_directory(variable):
        path = filedialog.askdirectory()
        if path:
            variable.set(path)

    def _track_changes(self):
        variables = (
            self.input_var,
            self.output_dir_var,
            self.overlay_mask_var,
            self.prompt_var,
            self.matanyone_height_var,
            self.sam3_height_var,
            self.num_tracked_objects_var,
            self.segment_length_var,
            self.segment_frames_var,
            self.ma_correction_frames_var,
            self.ma_correction_mode_var,
            self.ma_correction_sam_weight_var,
            self.debug_var,
            self.ignore_top_var,
            self.ignore_bottom_var,
            self.ignore_left_var,
            self.ignore_right_var,
            self.overlay_color_var,
            self.erode_var,
            self.dilate_var,
            self.alpha_erode_var,
            self.alpha_blur_var,
            self.alpha_contrast_var,
            self.alpha_gamma_var,
            self.sbs_var,
            self.sam3_sbs_var,
            self.operation_var,
        )
        for variable in variables:
            variable.trace_add("write", lambda *_: self.root.after_idle(self.update_command))
        self.update_command()

    def build_command(self, validate=False):
        input_path = self.input_var.get().strip()
        if validate and (not input_path or not os.path.exists(input_path)):
            raise ValueError("Select an existing video or folder.")

        command = [sys.executable, str(PIPELINE_PATH), input_path]
        output_dir = self.output_dir_var.get().strip()
        if validate and output_dir and os.path.exists(output_dir) and not os.path.isdir(output_dir):
            raise ValueError("Final video output directory must be a directory.")
        if output_dir:
            command.extend(["--output-dir", output_dir])
        command.extend(["--prompt", self.prompt_var.get().strip() or "agirl"])

        int_values = (
            ("--matanyone-height", self.matanyone_height_var.get(), 1, "MatAnyone2 height"),
            ("--sam3-height", self.sam3_height_var.get(), 1, "SAM3.1 height"),
            (
                "--num-tracked-objects",
                self.num_tracked_objects_var.get(),
                1,
                "Tracked objects",
            ),
        )
        for flag, raw, minimum, label in int_values:
            value = self._parse_number(raw, int, minimum, label, validate)
            if value is not None:
                command.extend([flag, str(value)])

        for flag, raw, label in (
            ("--erode", self.erode_var.get(), "MatAnyone erode"),
            ("--dilate", self.dilate_var.get(), "MatAnyone dilate"),
            ("--alpha-erode", self.alpha_erode_var.get(), "Alpha erode"),
        ):
            value = self._parse_number(raw, int, 0, label, validate)
            if value is not None:
                command.extend([flag, str(value)])

        for flag, raw, label in (
            ("--alpha-blur", self.alpha_blur_var.get(), "Alpha blur"),
            ("--alpha-contrast", self.alpha_contrast_var.get(), "Alpha contrast"),
            ("--alpha-gamma", self.alpha_gamma_var.get(), "Alpha gamma"),
        ):
            value = self._parse_number(raw, float, 0.0, label, validate)
            if value is not None:
                command.extend([flag, str(value)])

        segment_length = self._parse_number(
            self.segment_length_var.get(), float, 0.01, "Segment seconds", validate
        )
        if segment_length is not None:
            command.extend(["--segment-length", str(segment_length)])

        for flag, raw, label in (
            ("--segment-frames", self.segment_frames_var.get(), "Segment frames"),
            ("--ma-correction-frames", self.ma_correction_frames_var.get(), "MatAnyone correction frames"),
            ("--debug", self.debug_var.get(), "Debug seconds"),
        ):
            if raw.strip() and (flag != "--ma-correction-frames" or raw.strip() != "0"):
                value = self._parse_number(
                    raw, int, 0 if flag == "--ma-correction-frames" else 1, label, validate
                )
                if value is not None:
                    command.extend([flag, str(value)])

        command.extend(["--ma-correction-mode", self.ma_correction_mode_var.get()])
        correction_sam_weight = self._parse_number(
            self.ma_correction_sam_weight_var.get(),
            float,
            0.0,
            "SAM3 correction weight",
            validate,
        )
        if correction_sam_weight is not None:
            if validate and correction_sam_weight > 1.0:
                raise ValueError("SAM3 correction weight must be between 0 and 1.")
            command.extend(["--ma-correction-sam-weight", str(correction_sam_weight)])

        for flag, raw, label in (
            ("--ignore-top", self.ignore_top_var.get(), "Top fraction"),
            ("--ignore-bottom", self.ignore_bottom_var.get(), "Bottom fraction"),
            ("--ignore-left", self.ignore_left_var.get(), "Left fraction"),
            ("--ignore-right", self.ignore_right_var.get(), "Right fraction"),
        ):
            value = self._parse_number(raw, float, 0.0, label, validate)
            if value is not None:
                if validate and value > 1.0:
                    raise ValueError(f"{label} must be between 0 and 1.")
                command.extend([flag, str(value)])

        if self.keyframe_segments_var.get():
            command.append("--keyframe-segments")
        if self.crop_matanyone_var.get():
            command.append("--crop-matanyone")
        if self.add_box_var.get():
            command.extend(["--add-box", "True"])
        if self.sub_box_var.get():
            command.extend(["--sub-box", "True"])
        if self.show_plots_var.get():
            command.extend(["--show-plots", "True"])
        if self.sbs_var.get():
            command.append("--sbs")
        elif self.sam3_sbs_var.get():
            command.append("--sam3-sbs")
        if self.fisheye180_var.get():
            command.extend(["--fisheye180", "True"])

        operation = self.operation_var.get()
        if operation == "alpha":
            command.extend(["--alpha", "True"])
        elif operation == "all":
            command.extend(["--all", "True"])
        elif operation == "alpha-packer":
            command.extend(["--alpha-packer", "True"])
        elif operation == "overlay-mask":
            mask_path = self.overlay_mask_var.get().strip()
            if validate and (not mask_path or not os.path.isfile(mask_path)):
                raise ValueError("Select an existing mask for the overlay-mask mode.")
            if mask_path:
                command.extend(["--overlay-mask", mask_path])

        if operation in {"overlay", "all", "overlay-mask"}:
            color = self.overlay_color_var.get().strip()
            if color:
                command.extend(["--overlay-color", color])
        return command

    @staticmethod
    def _parse_number(raw, number_type, minimum, label, validate):
        text = raw.strip()
        if not text:
            return None
        try:
            value = number_type(text)
        except ValueError:
            if validate:
                raise ValueError(f"{label} must be a valid number.")
            return None
        if value < minimum:
            if validate:
                raise ValueError(f"{label} must be at least {minimum}.")
            return None
        return value

    def update_command(self):
        command = self.build_command()
        self.command_var.set(subprocess.list2cmdline(command))

    def copy_command(self):
        self.update_command()
        self.root.clipboard_clear()
        self.root.clipboard_append(self.command_var.get())
        self.log("Command copied to clipboard.")

    def start(self):
        if self.process and self.process.poll() is None:
            return
        try:
            command = self.build_command(validate=True)
        except ValueError as exc:
            messagebox.showerror("Invalid Settings", str(exc))
            return

        self.command_var.set(subprocess.list2cmdline(command))
        self.log(f"$ {self.command_var.get()}")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")

        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        try:
            self.process = subprocess.Popen(
                command,
                cwd=PIPELINE_PATH.parent,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
                creationflags=flags,
            )
        except OSError as exc:
            self.log(f"Could not start pipeline: {exc}")
            self._set_finished()
            messagebox.showerror("Start Failed", str(exc))
            return

        threading.Thread(target=self.read_process_output, daemon=True).start()

    def read_process_output(self):
        assert self.process is not None
        process = self.process
        if process.stdout:
            for line in process.stdout:
                self.log_queue.put(line.rstrip("\n"))
        return_code = process.wait()
        self.log_queue.put(("done", return_code))

    def drain_log(self):
        try:
            while True:
                item = self.log_queue.get_nowait()
                if isinstance(item, tuple) and item[0] == "done":
                    return_code = item[1]
                    if return_code == 0:
                        self.log("Pipeline completed successfully.")
                        messagebox.showinfo("Complete", "Pipeline completed successfully.")
                    else:
                        self.log(f"Pipeline stopped with exit code {return_code}.")
                    self._set_finished()
                else:
                    self.log(item)
        except queue.Empty:
            pass
        self.root.after(100, self.drain_log)

    def log(self, message):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def stop(self):
        if not self.process or self.process.poll() is not None:
            return
        self.log("Stopping pipeline...")
        try:
            if os.name == "nt":
                self.process.send_signal(subprocess.CTRL_BREAK_EVENT)
            else:
                self.process.terminate()
        except (OSError, ValueError):
            self.process.terminate()

    def _set_finished(self):
        self.process = None
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

    def close(self):
        if self.process and self.process.poll() is None:
            answer = messagebox.askyesno(
                "Process Running",
                "A pipeline process is still running. Stop it and close?",
            )
            if not answer:
                return
            self.stop()
        self.root.destroy()

def main():
    root = tk.Tk()
    PipelineApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
