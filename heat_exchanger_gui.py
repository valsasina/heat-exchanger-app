import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk, messagebox
from typing import Optional, Tuple
import numpy as np

# ----------------------------
# Optional dependency: thermo
# ----------------------------
try:
    from thermo import Chemical
    from thermo.heat_capacity import HeatCapacityLiquid, HeatCapacityGas

    THERMO_AVAILABLE = True
except Exception:
    THERMO_AVAILABLE = False


# ----------------------------
# Data containers
# ----------------------------
@dataclass
class FluidProps:
    cp_kjkgk: Optional[float]
    rho: Optional[float]
    mu: Optional[float]
    k: Optional[float]
    phase: Optional[str]


@dataclass
class EnergyState:
    Q_kw: Optional[float] = None
    dTm_C: Optional[float] = None

    # Component 1 = Tube side
    m_tube: Optional[float] = None
    chem_tube: Optional[str] = None
    p_tube_bar: Optional[float] = None
    t_in_tube_C: Optional[float] = None
    t_out_tube_C: Optional[float] = None
    rho_tube: Optional[float] = None

    # Component 2 = Shell side
    m_shell: Optional[float] = None
    chem_shell: Optional[str] = None
    p_shell_bar: Optional[float] = None
    t_in_shell_C: Optional[float] = None
    t_out_shell_C: Optional[float] = None
    rho_shell: Optional[float] = None


@dataclass
class GeometryState:
    U_guess: Optional[float] = None

    OD_m: Optional[float] = None
    ID_m: Optional[float] = None
    L_m: Optional[float] = None
    n_passes: Optional[int] = None
    Nt: Optional[int] = None

    Db_m: Optional[float] = None
    Ds_m: Optional[float] = None

    pitch_type: Optional[str] = None
    pitch_m: Optional[float] = None

    B_m: Optional[float] = None
    Ae_m2: Optional[float] = None

    u_tube: Optional[float] = None
    u_shell: Optional[float] = None


# ----------------------------
# Main App
# ----------------------------
class HeatExchangerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Shell and Tube Heat Exchanger Design")
        self.root.geometry("1200x800")

        # Main notebook
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.hx_frame = ttk.Frame(self.notebook)
        self.tube_frame = ttk.Frame(self.notebook)

        self.notebook.add(self.hx_frame, text="Energy Balance")
        self.notebook.add(self.tube_frame, text="Design Calculations")

        if not THERMO_AVAILABLE:
            messagebox.showwarning(
                "Library Missing",
                "Install 'thermo' library for automatic Cp/ρ/μ/k:\n\npip install thermo",
            )

        # Lists / constants
        self.chemical_list = [
            "Water", "Nitrogen", "Oxygen", "Carbon dioxide",
            "Methane", "Ethane", "Propane", "Butane", "Pentane",
            "Hexane", "Heptane", "Octane", "Benzene", "Toluene",
            "Ethanol", "Methanol", "Acetone", "Ammonia", "Hydrogen",
            "Helium", "Argon", "Ethylene glycol"
        ]

        self.tube_specs = {
            16: [1.2, 1.6, 2.0],
            20: [1.6, 2.0, 2.6],
            25: [1.6, 2.0, 2.6, 3.2],
            30: [1.6, 2.0, 2.6, 3.2],
            38: [2.0, 2.6, 3.2],
            50: [2.0, 2.6, 3.2],
        }
        self.tube_lengths = [1.83, 2.44, 3.66, 4.88, 6.10, 7.32]
        self.tube_passes = [2, 4, 6, 8]

        self.shell_types = [
            "Fixed tubesheet",
            "U-tube",
            "Outside packed head",
            "Split-ring floating head",
            "Pull-through floating head",
        ]
        self.pitch_types = ["Triangular", "Square"]

        self.bundle_constants = {
            "Triangular": {
                2: {"K1": 0.249, "n1": 2.207},
                4: {"K1": 0.175, "n1": 2.285},
                6: {"K1": 0.0743, "n1": 2.499},
                8: {"K1": 0.0365, "n1": 2.675},
            },
            "Square": {
                2: {"K1": 0.156, "n1": 2.291},
                4: {"K1": 0.158, "n1": 2.263},
                6: {"K1": 0.0402, "n1": 2.617},
                8: {"K1": 0.0332, "n1": 2.643},
            },
        }

        # State
        self.energy = EnergyState()
        self.geom = GeometryState()

        # Build UI
        self.create_hx_tab()
        self.create_tube_tab()

    # ----------------------------
    # Small helpers
    # ----------------------------
    def _write(self, widget: tk.Text, *lines: str) -> None:
        widget.insert(tk.END, "\n".join(lines) + "\n")

    def _rule(self, widget: tk.Text, width: int = 80, char: str = "=") -> None:
        widget.insert(tk.END, char * width + "\n")

    def _to_float(self, s: str) -> Optional[float]:
        s = (s or "").strip()
        if s == "":
            return None
        return float(s)

    def _get_entry_float(self, entry: tk.Entry) -> Optional[float]:
        return self._to_float(entry.get())

    # ----------------------------
    # Thermo properties (single source)
    # ----------------------------
    def fluid_props(self, chemical_name: str, t_c: float, p_bar: float) -> FluidProps:
        """
        Returns cp (kJ/kg/K), rho (kg/m3), mu (Pa*s), k (W/m/K), phase.
        """
        if (
            (not THERMO_AVAILABLE)
            or (chemical_name is None)
            or (chemical_name.strip() in ["", "Select chemical...", "──────────────"])
        ):
            return FluidProps(None, None, None, None, None)

        try:
            t_k = t_c + 273.15
            p_pa = p_bar * 100000.0  # bar -> Pa
            chem = Chemical(chemical_name, T=t_k, P=p_pa)
            phase = getattr(chem, "phase", None)

            cp_kjkgk = None
            try:
                if phase == "l":
                    cp_obj = HeatCapacityLiquid(CASRN=chem.CAS, MW=chem.MW)
                else:
                    cp_obj = HeatCapacityGas(CASRN=chem.CAS, MW=chem.MW)
                cp_molar = cp_obj.T_dependent_property(t_k)  # J/mol/K
                if cp_molar is not None and chem.MW:
                    cp_kjkgk = (cp_molar / chem.MW)  # kJ/kg/K
            except Exception:
                cp_kjkgk = None

            rho = getattr(chem, "rho", None)
            mu = getattr(chem, "mu", None)
            k = getattr(chem, "k", None)

            return FluidProps(cp_kjkgk, rho, mu, k, phase)
        except Exception:
            return FluidProps(None, None, None, None, None)

    # ----------------------------
    # Heat exchanger temperature analysis
    # ----------------------------
    def calculate_lmtd(self, T1, T2, t1, t2) -> Tuple[float, float, float]:
        dT1 = T1 - t2
        dT2 = T2 - t1
        if dT1 <= 0 or dT2 <= 0:
            raise ValueError("Invalid temperature configuration (non-positive ΔT).")
        if abs(dT1 - dT2) < 1e-12:
            return dT1, dT1, dT2
        lmtd = (dT1 - dT2) / np.log(dT1 / dT2)
        return lmtd, dT1, dT2

    def calculate_ft_factor_1shell(self, T1, T2, t1, t2) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if abs(T1 - t1) < 1e-12 or abs(t2 - t1) < 1e-12:
            return None, None, None

        P = (t2 - t1) / (T1 - t1)
        R = (T1 - T2) / (t2 - t1)

        if P <= 0 or P >= 1:
            return None, P, R
        if abs(R - 1.0) < 1e-6:
            return None, P, R

        try:
            s = np.sqrt(R * R + 1.0)
            num = s / (R - 1.0) * np.log((1.0 - P) / (1.0 - P * R))

            den_arg1 = 2.0 - P * (R + 1.0 - s)
            den_arg2 = 2.0 - P * (R + 1.0 + s)
            if den_arg1 <= 0 or den_arg2 <= 0:
                return None, P, R
            den = np.log(den_arg1 / den_arg2)
            if abs(den) < 1e-12:
                return None, P, R

            Ft = num / den
            if Ft <= 0:
                return None, P, R
            return Ft, P, R
        except Exception:
            return None, P, R

    # ----------------------------
    # Solving one missing parameter
    # ----------------------------
    def _infer_hot_stream(self, t1_in, t1_out, t2_in, t2_out) -> Optional[int]:
        """
        Returns 1 if component 1 likely hot, 2 if component 2 likely hot, else None.
        """
        # best signal: inlet temps
        if t1_in is not None and t2_in is not None:
            return 1 if t1_in > t2_in else 2
        # fallback: outlet temps
        if t1_out is not None and t2_out is not None:
            return 1 if t1_out > t2_out else 2
        return None

    def solve_for_temperature_iterative(
        self,
        Q_kw: float,
        m: float,
        chem: str,
        p_bar: float,
        t_known: float,
        is_solving_inlet: bool,
        is_hot_stream: bool,
        max_iter: int = 60,
        tol: float = 1e-3,
    ) -> Tuple[Optional[float], Optional[FluidProps], Optional[float]]:
        """
        Iterative solve because Cp may vary with temperature.
        Returns (t_unknown, props_at_final_mean, t_mean_final).
        """
        if m <= 0:
            return None, None
        if Q_kw <= 0:
            return None, None

        # Initial guess: +- 10 C based on expected direction
        if is_hot_stream:
            # hot stream cools: Tout < Tin
            t_guess = (t_known + 10.0) if is_solving_inlet else (t_known - 10.0)
        else:
            # cold stream heats: Tout > Tin
            t_guess = (t_known - 10.0) if is_solving_inlet else (t_known + 10.0)

        for _ in range(max_iter):
            t_mean = 0.5 * (t_guess + t_known)
            cp = self.fluid_props(chem, t_mean, p_bar).cp_kjkgk

            if cp is None or cp <= 0:
                return None, None

            dT = Q_kw / (m * cp)  # because Q_kw = m*cp*ΔT (with cp in kJ/kgK)

            # Update unknown based on heating/cooling expectation
            if is_hot_stream:
                # Q = m*cp*(Tin - Tout) = m*cp*dT
                if is_solving_inlet:
                    t_new = t_known + dT  # Tin = Tout + dT
                else:
                    t_new = t_known - dT  # Tout = Tin - dT
            else:
                # cold: Q = m*cp*(Tout - Tin) = m*cp*dT
                if is_solving_inlet:
                    t_new = t_known - dT  # Tin = Tout - dT
                else:
                    t_new = t_known + dT  # Tout = Tin + dT

            if abs(t_new - t_guess) < tol:
                t_mean_final = 0.5 * (t_new + t_known)
                props_final = self.fluid_props(chem, t_mean_final, p_bar)
                return t_new, props_final, t_mean_final
            
            t_guess = t_new

        # max-iter fallback: still return best guess + props at final mean
        t_mean_final = 0.5 * (t_guess + t_known)
        props_final = self.fluid_props(chem, t_mean_final, p_bar)
        return t_guess, props_final, t_mean_final

    # ----------------------------
    # Tab 1: Energy Balance UI
    # ----------------------------
    def create_hx_tab(self):
        title = tk.Label(self.hx_frame, text="Energy Balance", font=("Arial", 16, "bold"))
        title.pack(pady=15)

        top = tk.Frame(self.hx_frame)
        top.pack(pady=5)

        comp1 = ttk.LabelFrame(top, text="Component 1 (Tube Side)", padding=12)
        comp2 = ttk.LabelFrame(top, text="Component 2 (Shell Side)", padding=12)
        comp1.grid(row=0, column=0, padx=10, pady=5, sticky="n")
        comp2.grid(row=0, column=1, padx=10, pady=5, sticky="n")

        self.comp_widgets = {}

        def make_component_ui(frame, idx: int):
            tk.Label(frame, text="Chemical:", font=("Arial", 9)).grid(row=0, column=0, sticky="e", padx=5, pady=4)
            chem_var = tk.StringVar()
            chem_dd = ttk.Combobox(frame, textvariable=chem_var, values=self.chemical_list, state="normal", width=22)
            chem_dd.grid(row=0, column=1, sticky="w", padx=5, pady=4)
            chem_dd.set("Select chemical...")

            # Add placeholder instruction
            def on_focus_in(event):
                if chem_dd.get() == "Select chemical...":
                    chem_dd.set("")
            
            def on_focus_out(event):
                if chem_dd.get().strip() == "":
                    chem_dd.set("Select chemical...")
                else:
                    self.update_properties(idx)  
            
            chem_dd.bind("<FocusIn>", on_focus_in)
            chem_dd.bind("<FocusOut>", on_focus_out)

            # Add hint
            hint = tk.Label(frame, text="Type name or CAS (e.g., 7732-18-5)", 
                        font=("Arial", 7), fg="gray")
            hint.grid(row=0, column=2, sticky="w", padx=2)

            tk.Label(frame, text="Pressure (bar):", font=("Arial", 9)).grid(row=1, column=0, sticky="e", padx=5, pady=4)
            p_var = tk.StringVar(value="1.013")
            p_entry = tk.Entry(frame, textvariable=p_var, width=12)
            p_entry.grid(row=1, column=1, sticky="w", padx=5, pady=4)

            tk.Label(frame, text="Flowrate (kg/s):", font=("Arial", 9)).grid(row=2, column=0, sticky="e", padx=5, pady=4)
            m_entry = tk.Entry(frame, width=12)
            m_entry.grid(row=2, column=1, sticky="w", padx=5, pady=4)

            tk.Label(frame, text="T in (°C):", font=("Arial", 9)).grid(row=3, column=0, sticky="e", padx=5, pady=4)
            tin_entry = tk.Entry(frame, width=12)
            tin_entry.grid(row=3, column=1, sticky="w", padx=5, pady=4)

            tk.Label(frame, text="T out (°C):", font=("Arial", 9)).grid(row=4, column=0, sticky="e", padx=5, pady=4)
            tout_entry = tk.Entry(frame, width=12)
            tout_entry.grid(row=4, column=1, sticky="w", padx=5, pady=4)

            ttk.Separator(frame, orient="horizontal").grid(row=5, column=0, columnspan=3, sticky="ew", pady=8)

            tk.Label(frame, text="Cp (kJ/kg·K):", font=("Arial", 9)).grid(row=6, column=0, sticky="e", padx=5, pady=3)
            cp_disp = tk.Label(frame, text="--", font=("Arial", 9, "bold"), fg="blue", width=14, anchor="w")
            cp_disp.grid(row=6, column=1, sticky="w", padx=5, pady=3)

            tk.Label(frame, text="Density (kg/m³):", font=("Arial", 9)).grid(row=7, column=0, sticky="e", padx=5, pady=3)
            rho_disp = tk.Label(frame, text="--", font=("Arial", 9, "bold"), fg="blue", width=14, anchor="w")
            rho_disp.grid(row=7, column=1, sticky="w", padx=5, pady=3)

            tk.Label(frame, text="Viscosity (mPa·s):", font=("Arial", 9)).grid(row=8, column=0, sticky="e", padx=5, pady=3)
            mu_disp = tk.Label(frame, text="--", font=("Arial", 9, "bold"), fg="blue", width=14, anchor="w")
            mu_disp.grid(row=8, column=1, sticky="w", padx=5, pady=3)

            tk.Label(frame, text="k (W/m·K):", font=("Arial", 9)).grid(row=9, column=0, sticky="e", padx=5, pady=3)
            k_disp = tk.Label(frame, text="--", font=("Arial", 9, "bold"), fg="blue", width=14, anchor="w")
            k_disp.grid(row=9, column=1, sticky="w", padx=5, pady=3)

            info = tk.Label(frame, text="", font=("Arial", 8), fg="gray", justify="left")
            info.grid(row=10, column=0, columnspan=2, sticky="w", padx=5, pady=(6, 0))

            # Bind updates
            chem_dd.bind("<<ComboboxSelected>>", lambda _e: self.update_properties(idx))
            p_entry.bind("<FocusOut>", lambda _e: self.update_properties(idx))
            tin_entry.bind("<FocusOut>", lambda _e: self.update_properties(idx))
            tout_entry.bind("<FocusOut>", lambda _e: self.update_properties(idx))

            self.comp_widgets[idx] = {
                "chem_var": chem_var,
                "p_var": p_var,
                "m_entry": m_entry,
                "tin_entry": tin_entry,
                "tout_entry": tout_entry,
                "cp_disp": cp_disp,
                "rho_disp": rho_disp,
                "mu_disp": mu_disp,
                "k_disp": k_disp,
                "info": info,
            }

        make_component_ui(comp1, 1)
        make_component_ui(comp2, 2)

        btns = tk.Frame(self.hx_frame)
        btns.pack(pady=10)

        tk.Button(btns, text="Update Properties", command=self.update_all_properties, width=20).grid(row=0, column=0, padx=8)
        tk.Button(btns, text="Calculate Energy Balance", command=self.calculate_energy_balance, width=25).grid(row=0, column=1, padx=8)
        tk.Button(btns, text="Clear All", command=self.clear_all, width=15).grid(row=0, column=2, padx=8)

        self.results_text = tk.Text(self.hx_frame, height=16, width=95, font=("Courier", 9))
        self.results_text.pack(padx=15, pady=10)

    def validate_chemical(self, chemical_input: str) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Validates if a chemical can be found by thermo library.
        Accepts both chemical names and CAS numbers.
        
        Returns:
            Tuple of (is_valid, chemical_id, cas_number)
        """
        if not THERMO_AVAILABLE:
            return False, None, None
        
        chemical_input = (chemical_input or "").strip()
        
        # Skip validation for placeholder text
        if chemical_input in ["", "Select chemical...", "──────────────"]:
            return False, None, None
        
        try:
            chem = Chemical(chemical_input, T=298.15, P=101325)
            cas = getattr(chem, 'CAS', None)
            
            # Use 'name' property instead of 'ID' to get the actual chemical name
            chem_name = getattr(chem, 'name', None)
            
            # Fallback to ID if name is not available
            if chem_name is None:
                chem_name = getattr(chem, 'ID', chemical_input)
            
            if cas:
                return True, chem_name, cas
            else:
                return False, None, None
                
        except Exception as e:
            # Chemical not found
            return False, None, None

    def _component_inputs(self, idx: int):
        w = self.comp_widgets[idx]
        chem = w["chem_var"].get()
        p_bar = self._to_float(w["p_var"].get())
        m = self._get_entry_float(w["m_entry"])
        tin = self._get_entry_float(w["tin_entry"])
        tout = self._get_entry_float(w["tout_entry"])
        return chem, p_bar, m, tin, tout, w

    def update_all_properties(self):
        self.update_properties(1)
        self.update_properties(2)

    def update_properties(self, component: int):
        chem, p_bar, m, tin, tout, w = self._component_inputs(component)

        # Validate chemical input
        is_valid, chem_id, cas = self.validate_chemical(chem)
        
        if not is_valid:
            w["info"].config(text=f"⚠ Chemical '{chem}' not found. Enter name or CAS number.", fg="red")
            w["cp_disp"].config(text="--")
            w["rho_disp"].config(text="--")
            w["mu_disp"].config(text="--")
            w["k_disp"].config(text="--")
            return
        
        # Display found chemical info
        if cas:
            w["info"].config(text=f"✓ Found: {chem_id} (CAS: {cas})", fg="green")

        # Clear displayed if not enough inputs
        if p_bar is None:
            w["info"].config(text="Enter a valid pressure (bar).")
            return

        # Mean temperature needs at least one temperature
        if tin is None and tout is None:
            w["info"].config(text="Enter Tin/Tout to compute properties.")
            return
        if tin is None:
            tin = tout
        if tout is None:
            tout = tin
        tmean = 0.5 * (tin + tout)

        props = self.fluid_props(chem, tmean, p_bar)
        w["cp_disp"].config(text=f"{props.cp_kjkgk:.4f}" if props.cp_kjkgk is not None else "--")
        w["rho_disp"].config(text=f"{props.rho:.2f}" if props.rho is not None else "--")
        w["mu_disp"].config(text=f"{(props.mu * 1000):.4f}" if props.mu is not None else "--")  # Pa*s -> mPa*s
        w["k_disp"].config(text=f"{props.k:.5f}" if props.k is not None else "--")
        # Always show chemical name with properties
        if props.phase:
            w["info"].config(
                text=f"{chem_id} | T={tmean:.1f}°C, P={p_bar:.2f} bar, phase={props.phase}, CAS: {cas}", 
                fg="blue"
            )
        else:
            w["info"].config(text=f"{chem_id} (CAS: {cas}) - Property info not available", fg="orange")

    def calculate_energy_balance(self):
        try:
            self.results_text.delete(1.0, tk.END)

            chem1, p1, m1, t1_in, t1_out, w1 = self._component_inputs(1)
            chem2, p2, m2, t2_in, t2_out, w2 = self._component_inputs(2)

            if chem1 in ["Select chemical...", "──────────────", ""] or chem2 in ["Select chemical...", "──────────────", ""]:
                messagebox.showerror("Input Error", "Please select valid chemicals for both components.")
                return
            if p1 is None or p2 is None:
                messagebox.showerror("Input Error", "Please enter valid pressures for both components.")
                return

            vals = [m1, t1_in, t1_out, m2, t2_in, t2_out]
            none_count = sum(v is None for v in vals)

            if none_count > 1:
                messagebox.showerror("Input Error", "Please leave exactly ONE field blank (or none) to calculate.")
                return

            hot_stream = self._infer_hot_stream(t1_in, t1_out, t2_in, t2_out)

            # If no missing: compute directly (using cp at mean)
            if none_count == 0:
                cp1 = self.fluid_props(chem1, 0.5*(t1_in + t1_out), p1).cp_kjkgk
                cp2 = self.fluid_props(chem2, 0.5*(t2_in + t2_out), p2).cp_kjkgk
                if cp1 is None or cp2 is None:
                    messagebox.showerror("Cp Error", "Cannot compute Cp.")
                    return

                Q1 = m1 * cp1 * abs(t1_out - t1_in)  # kW
                Q2 = m2 * cp2 * abs(t2_out - t2_in)  # kW

            else:
                # One missing: compute Q from known side then solve missing
                # Determine which side is fully known for Q
                # We'll prefer using the side that has m, tin, tout present.
                def side_complete(m, tin, tout):
                    return (m is not None) and (tin is not None) and (tout is not None)
                
                # mean temps for Cp evaluation (when the side is complete)
                tmean1 = 0.5 * (t1_in + t1_out) if (t1_in is not None and t1_out is not None) else None
                tmean2 = 0.5 * (t2_in + t2_out) if (t2_in is not None and t2_out is not None) else None

                if side_complete(m1, t1_in, t1_out):
                    cp1 = self.fluid_props(chem1, tmean1, p1).cp_kjkgk
                    if cp1 is None:
                        messagebox.showerror("Cp Error", "Cannot compute Cp for component 1.")
                        return
                    Q_known = m1 * cp1 * abs(t1_out - t1_in)
                    known_side = 1
                elif side_complete(m2, t2_in, t2_out):
                    cp2 = self.fluid_props(chem2, tmean2, p2).cp_kjkgk
                    if cp2 is None:
                        messagebox.showerror("Cp Error", "Cannot compute Cp for component 2.")
                        return
                    Q_known = m2 * cp2 * abs(t2_out - t2_in)
                    known_side = 2
                else:
                    messagebox.showerror("Input Error", "Not enough information to compute Q from either side.")
                    return

                # Now solve the missing parameter on the other side (or same side)
                # Identify missing field:
                missing_name = None
                if m1 is None:
                    missing_name = "m1"
                elif t1_in is None:
                    missing_name = "t1_in"
                elif t1_out is None:
                    missing_name = "t1_out"
                elif m2 is None:
                    missing_name = "m2"
                elif t2_in is None:
                    missing_name = "t2_in"
                elif t2_out is None:
                    missing_name = "t2_out"

                if missing_name is None:
                    messagebox.showerror("Error", "Could not identify missing field.")
                    return

                # Decide hot/cold for each side (needed for temperature solve direction)
                # If uncertain, default: component with higher inlet is hot; else assume comp1 hot.
                if hot_stream is None:
                    hot_stream = 1

                is_hot_1 = (hot_stream == 1)
                is_hot_2 = (hot_stream == 2)

                # Solve cases
                if missing_name == "m1":
                    if t1_in is None or t1_out is None:
                        messagebox.showerror("Input Error", "To solve m1, T1 in/out must be provided.")
                        return
                    cp1 = self.fluid_props(chem1, tmean1, p1).cp_kjkgk
                    if cp1 is None or cp1 <= 0:
                        messagebox.showerror("Cp Error", "Cannot compute Cp1.")
                        return
                    m1 = Q_known / (cp1 * abs(t1_out - t1_in))
                    w1["m_entry"].delete(0, tk.END)
                    w1["m_entry"].insert(0, f"{m1:.6f}")

                elif missing_name == "m2":
                    if t2_in is None or t2_out is None:
                        messagebox.showerror("Input Error", "To solve m2, T2 in/out must be provided.")
                        return
                    cp2 = self.fluid_props(chem2, tmean2, p2).cp_kjkgk
                    if cp2 is None or cp2 <= 0:
                        messagebox.showerror("Cp Error", "Cannot compute Cp2.")
                        return
                    m2 = Q_known / (cp2 * abs(t2_out - t2_in))
                    w2["m_entry"].delete(0, tk.END)
                    w2["m_entry"].insert(0, f"{m2:.6f}")

                elif missing_name in ["t1_in", "t1_out"]:
                    if m1 is None:
                        messagebox.showerror("Input Error", "To solve T1, m1 must be provided.")
                        return
                    # Need known temperature
                    if missing_name == "t1_in":
                        if t1_out is None:
                            messagebox.showerror("Input Error", "To solve T1in, T1out must be provided.")
                            return
                        t_unknown, props_used, tmean_used = self.solve_for_temperature_iterative(
                            Q_known, m1, chem1, p1, t1_out, is_solving_inlet=True, is_hot_stream=is_hot_1
                        )
                        if t_unknown is None or props_used is None:
                            messagebox.showerror("Solve Error", "Could not solve for T1in.")
                            return

                        t1_in = t_unknown
                        w1["tin_entry"].delete(0, tk.END)
                        w1["tin_entry"].insert(0, f"{t1_in:.4f}")

                        # Update displayed properties at the final mean temperature used by the solver
                        w1["cp_disp"].config(text=f"{props_used.cp_kjkgk:.4f}" if props_used.cp_kjkgk is not None else "--")
                        w1["rho_disp"].config(text=f"{props_used.rho:.2f}" if props_used.rho is not None else "--")
                        w1["mu_disp"].config(text=f"{(props_used.mu * 1000):.4f}" if props_used.mu is not None else "--")
                        w1["k_disp"].config(text=f"{props_used.k:.5f}" if props_used.k is not None else "--")
                        w1["info"].config(
                            text=f"T={tmean_used:.1f}°C, P={p1:.2f} bar, phase={props_used.phase}"
                            if props_used.phase else "Property info not available."
                        )
                    else:
                        if t1_in is None:
                            messagebox.showerror("Input Error", "To solve T1out, T1in must be provided.")
                            return
                        t_unknown, props_used, tmean_used = self.solve_for_temperature_iterative(
                            Q_known, m1, chem1, p1, t1_in, is_solving_inlet=False, is_hot_stream=is_hot_1
                        )
                        if t_unknown is None or props_used is None:
                            messagebox.showerror("Solve Error", "Could not solve for T1out.")
                            return

                        t1_out = t_unknown
                        w1["tout_entry"].delete(0, tk.END)
                        w1["tout_entry"].insert(0, f"{t1_out:.4f}")

                        # Update displayed properties at the final mean temperature used by the solver
                        w1["cp_disp"].config(text=f"{props_used.cp_kjkgk:.4f}" if props_used.cp_kjkgk is not None else "--")
                        w1["rho_disp"].config(text=f"{props_used.rho:.2f}" if props_used.rho is not None else "--")
                        w1["mu_disp"].config(text=f"{(props_used.mu * 1000):.4f}" if props_used.mu is not None else "--")
                        w1["k_disp"].config(text=f"{props_used.k:.5f}" if props_used.k is not None else "--")
                        w1["info"].config(
                            text=f"T={tmean_used:.1f}°C, P={p1:.2f} bar, phase={props_used.phase}"
                            if props_used.phase else "Property info not available."
                        )

                elif missing_name in ["t2_in", "t2_out"]:
                    if m2 is None:
                        messagebox.showerror("Input Error", "To solve T2, m2 must be provided.")
                        return
                    if missing_name == "t2_in":
                        if t2_out is None:
                            messagebox.showerror("Input Error", "To solve T2in, T2out must be provided.")
                            return
                        t_unknown, props_used, tmean_used = self.solve_for_temperature_iterative(
                            Q_known, m2, chem2, p2, t2_out, is_solving_inlet=True, is_hot_stream=is_hot_2
                        )
                        if t_unknown is None or props_used is None:
                            messagebox.showerror("Solve Error", "Could not solve for T2in.")
                            return

                        t2_in = t_unknown
                        w2["tin_entry"].delete(0, tk.END)
                        w2["tin_entry"].insert(0, f"{t2_in:.4f}")

                        # Update displayed properties at the final mean temperature used by the solver
                        w2["cp_disp"].config(text=f"{props_used.cp_kjkgk:.4f}" if props_used.cp_kjkgk is not None else "--")
                        w2["rho_disp"].config(text=f"{props_used.rho:.2f}" if props_used.rho is not None else "--")
                        w2["mu_disp"].config(text=f"{(props_used.mu * 1000):.4f}" if props_used.mu is not None else "--")
                        w2["k_disp"].config(text=f"{props_used.k:.5f}" if props_used.k is not None else "--")
                        w2["info"].config(
                            text=f"T={tmean_used:.1f}°C, P={p2:.2f} bar, phase={props_used.phase}"
                            if props_used.phase else "Property info not available."
                        )
                    else:
                        if t2_in is None:
                            messagebox.showerror("Input Error", "To solve T2out, T2in must be provided.")
                            return
                        t_unknown, props_used, tmean_used = self.solve_for_temperature_iterative(
                            Q_known, m2, chem2, p2, t2_in, is_solving_inlet=False, is_hot_stream=is_hot_2
                        )
                        if t_unknown is None or props_used is None:
                            messagebox.showerror("Solve Error", "Could not solve for T2out.")
                            return

                        t2_out = t_unknown
                        w2["tout_entry"].delete(0, tk.END)
                        w2["tout_entry"].insert(0, f"{t2_out:.4f}")

                        # Update displayed properties at the final mean temperature used by the solver
                        w2["cp_disp"].config(text=f"{props_used.cp_kjkgk:.4f}" if props_used.cp_kjkgk is not None else "--")
                        w2["rho_disp"].config(text=f"{props_used.rho:.2f}" if props_used.rho is not None else "--")
                        w2["mu_disp"].config(text=f"{(props_used.mu * 1000):.4f}" if props_used.mu is not None else "--")
                        w2["k_disp"].config(text=f"{props_used.k:.5f}" if props_used.k is not None else "--")
                        w2["info"].config(
                            text=f"T={tmean_used:.1f}°C, P={p2:.2f} bar, phase={props_used.phase}"
                            if props_used.phase else "Property info not available."
                        )

                # after solve, recompute mean temperatures now that missing value is filled in
                if (t1_in is None) or (t1_out is None) or (t2_in is None) or (t2_out is None):
                    messagebox.showerror("Solve Error", "Temperatures incomplete after solving.")
                    return

                tmean1 = 0.5 * (t1_in + t1_out)
                tmean2 = 0.5 * (t2_in + t2_out)

                props1 = self.fluid_props(chem1, tmean1, p1)
                props2 = self.fluid_props(chem2, tmean2, p2)

                cp1 = props1.cp_kjkgk
                cp2 = props2.cp_kjkgk
                
                if cp1 is None or cp2 is None:
                    messagebox.showerror("Cp Error", "Cannot compute Cp after solving.")
                    return

                Q1 = m1 * cp1 * abs(t1_out - t1_in)
                Q2 = m2 * cp2 * abs(t2_out - t2_in)

            # Display energy balance results
            self._rule(self.results_text, 70, "=")
            self._write(self.results_text, "HEAT EXCHANGER ENERGY BALANCE")
            self._rule(self.results_text, 70, "=")
            self._write(self.results_text, "")

            self._write(self.results_text, "Component 1 (Tube Side):")
            self._write(self.results_text, f"  Q1 = m1 × Cp1 × |T1out - T1in|")
            self._write(self.results_text, f"  Q1 = {m1:.6f} × {cp1:.4f} × |{t1_out:.4f} - {t1_in:.4f}| = {Q1:.4f} kW")
            self._write(self.results_text, "")

            self._write(self.results_text, "Component 2 (Shell Side):")
            self._write(self.results_text, f"  Q2 = m2 × Cp2 × |T2out - T2in|")
            self._write(self.results_text, f"  Q2 = {m2:.6f} × {cp2:.4f} × |{t2_out:.4f} - {t2_in:.4f}| = {Q2:.4f} kW")
            self._write(self.results_text, "")

            diff = abs(Q1 - Q2)
            percent_diff = (diff / max(Q1, Q2) * 100.0) if max(Q1, Q2) > 0 else 0.0
            self._write(self.results_text, "Energy Balance Check:")
            self._write(self.results_text, f"  Difference = {diff:.4f} kW ({percent_diff:.2f}%)")
            self._write(self.results_text, "  ✓ Energy balance satisfied!" if percent_diff < 1.0 else "  ✗ Energy balance NOT satisfied!")
            self._write(self.results_text, "")

            # Temperature analysis: identify hot/cold streams for counter-current assignment
            hot_stream = self._infer_hot_stream(t1_in, t1_out, t2_in, t2_out) or 1
            if hot_stream == 1:
                T1, T2 = t1_in, t1_out
                t1, t2 = t2_in, t2_out
            else:
                T1, T2 = t2_in, t2_out
                t1, t2 = t1_in, t1_out

            try:
                lmtd, dT1, dT2 = self.calculate_lmtd(T1, T2, t1, t2)

                self._rule(self.results_text, 70, "=")
                self._write(self.results_text, "TEMPERATURE ANALYSIS")
                self._rule(self.results_text, 70, "=")
                self._write(self.results_text, "")
                self._write(self.results_text, "Log Mean Temperature Difference (LMTD):")
                self._write(self.results_text, f"  ΔT1 = {dT1:.4f} °C")
                self._write(self.results_text, f"  ΔT2 = {dT2:.4f} °C")
                self._write(self.results_text, f"  ΔTlm = {lmtd:.4f} °C")
                self._write(self.results_text, "")

                Ft, P, R = self.calculate_ft_factor_1shell(T1, T2, t1, t2)
                if Ft is None:
                    self._write(self.results_text, "Ft: could not be computed for these temperatures (P/R out of range).")
                    corrected = lmtd
                else:
                    self._write(self.results_text, "Correction Factor (Ft):")
                    self._write(self.results_text, f"  P = {P:.4f}, R = {R:.4f}, Ft = {Ft:.4f}")
                    corrected = Ft * lmtd
                    self._write(self.results_text, "")
                    self._write(self.results_text, f"Corrected Mean Temperature Difference: ΔTlm = {corrected:.4f} °C")

            except Exception as e:
                corrected = None
                self._write(self.results_text, f"Error calculating LMTD/Ft: {e}")

            # Store for other tabs
            Q_avg = 0.5 * (Q1 + Q2)
            self.energy.Q_kw = Q_avg
            self.energy.dTm_C = corrected

            # Store tube side
            self.energy.m_tube = m1
            self.energy.chem_tube = chem1
            self.energy.p_tube_bar = p1
            self.energy.t_in_tube_C = t1_in
            self.energy.t_out_tube_C = t1_out

            # Store shell side
            self.energy.m_shell = m2
            self.energy.chem_shell = chem2
            self.energy.p_shell_bar = p2
            self.energy.t_in_shell_C = t2_in
            self.energy.t_out_shell_C = t2_out

            # Update densities (best effort)
            tmean1 = 0.5 * (t1_in + t1_out)
            tmean2 = 0.5 * (t2_in + t2_out)

            rho1 = self.fluid_props(chem1, tmean1, p1).rho
            rho2 = self.fluid_props(chem2, tmean2, p2).rho

            self.energy.rho_tube = rho1 if rho1 is not None else 1000.0
            self.energy.rho_shell = rho2 if rho2 is not None else 1000.0

        except Exception as e:
            messagebox.showerror("Calculation Error", f"Error: {e}")

    def clear_all(self):
        # Reset entries and displays
        for idx in [1, 2]:
            chem, p_bar, m, tin, tout, w = self._component_inputs(idx)
            w["chem_var"].set("Select chemical...")
            w["p_var"].set("1.013")

            for key in ["m_entry", "tin_entry", "tout_entry"]:
                w[key].delete(0, tk.END)
            w["cp_disp"].config(text="--")
            w["rho_disp"].config(text="--")
            w["mu_disp"].config(text="--")
            w["k_disp"].config(text="--")
            w["info"].config(text="")

        self.results_text.delete(1.0, tk.END)

        # Clear states
        self.energy = EnergyState()
        self.geom = GeometryState()

    # ----------------------------
    # Tab 2: Geometric Design
    # ----------------------------
    def get_bundle_constants(self, pitch_type: str, n_passes: int):
        if pitch_type not in self.bundle_constants:
            return None, None
        if n_passes not in self.bundle_constants[pitch_type]:
            return None, None
        d = self.bundle_constants[pitch_type][n_passes]
        return d["K1"], d["n1"]

    def calculate_clearance_mm(self, shell_type: str, Db_m: float) -> Optional[float]:
        # same logic as your original, but doc/units are consistent here (Db in meters, clearance in mm)
        if shell_type in ["Fixed tubesheet", "U-tube"]:
            return 10.0 * Db_m + 8.0
        if shell_type == "Outside packed head":
            return 37.5
        if shell_type == "Split-ring floating head":
            return 27.5 * Db_m + 44.5
        if shell_type == "Pull-through floating head":
            return 9.0 * Db_m + 86.2
        return None

    def create_tube_tab(self):
        title = tk.Label(self.tube_frame, text="Design Calculations", font=("Arial", 16, "bold"))
        title.pack(pady=15)

        # Overall Heat Transfer Coefficient - Standalone at top
        u_frame = tk.Frame(self.tube_frame)
        u_frame.pack(pady=10)
        
        tk.Label(u_frame, text="Guess of Overall Heat Transfer Coefficient U (W/m²·°C):", font=("Arial", 10, "bold")).pack(side="left", padx=5)
        self.U_var = tk.StringVar(value="600")
        self.U_entry = tk.Entry(u_frame, textvariable=self.U_var, width=15, font=("Arial", 10))
        self.U_entry.pack(side="left", padx=5)

        # Container frame for centered two-column layout
        container = tk.Frame(self.tube_frame)
        container.pack(pady=5)

        tube_input = ttk.LabelFrame(container, text="Tube Parameters", padding=12)
        shell_input = ttk.LabelFrame(container, text="Shell Parameters", padding=12)
        tube_input.grid(row=0, column=0, padx=10, pady=5, sticky="n")
        shell_input.grid(row=0, column=1, padx=10, pady=5, sticky="n")

        # Tube Parameters
        tk.Label(tube_input, text="Outside Tube Diameter (mm):", font=("Arial", 9)).grid(row=0, column=0, sticky="e", padx=5, pady=8)
        self.OD_var = tk.StringVar()
        self.OD_dropdown = ttk.Combobox(tube_input, textvariable=self.OD_var, values=list(self.tube_specs.keys()), state="readonly", width=22, font=("Arial", 9))
        self.OD_dropdown.grid(row=0, column=1, sticky="w", padx=5, pady=8)
        self.OD_dropdown.set("Select OD...")
        self.OD_dropdown.bind("<<ComboboxSelected>>", self.update_thickness_options)

        tk.Label(tube_input, text="Tube Thickness (mm):", font=("Arial", 9)).grid(row=1, column=0, sticky="e", padx=5, pady=8)
        self.thickness_var = tk.StringVar()
        self.thickness_dropdown = ttk.Combobox(tube_input, textvariable=self.thickness_var, values=[], state="readonly", width=22, font=("Arial", 9))
        self.thickness_dropdown.grid(row=1, column=1, sticky="w", padx=5, pady=8)
        self.thickness_dropdown.set("Select thickness...")

        tk.Label(tube_input, text="Tube Length (m):", font=("Arial", 9)).grid(row=2, column=0, sticky="e", padx=5, pady=8)
        self.length_var = tk.StringVar()
        self.length_dropdown = ttk.Combobox(tube_input, textvariable=self.length_var, values=self.tube_lengths, state="readonly", width=22, font=("Arial", 9))
        self.length_dropdown.grid(row=2, column=1, sticky="w", padx=5, pady=8)
        self.length_dropdown.set("Select length...")

        tk.Label(tube_input, text="Number of Tube Passes:", font=("Arial", 9)).grid(row=3, column=0, sticky="e", padx=5, pady=8)
        self.passes_var = tk.StringVar()
        self.passes_dropdown = ttk.Combobox(tube_input, textvariable=self.passes_var, values=self.tube_passes, state="readonly", width=22, font=("Arial", 9))
        self.passes_dropdown.grid(row=3, column=1, sticky="w", padx=5, pady=8)
        self.passes_dropdown.set("Select passes...")

        tk.Label(tube_input, text="Tube Pitch Type:", font=("Arial", 9)).grid(row=4, column=0, sticky="e", padx=5, pady=8)
        self.pitch_type_var = tk.StringVar()
        self.pitch_type_dropdown = ttk.Combobox(tube_input, textvariable=self.pitch_type_var, values=self.pitch_types, state="readonly", width=22, font=("Arial", 9))
        self.pitch_type_dropdown.grid(row=4, column=1, sticky="w", padx=5, pady=8)
        self.pitch_type_dropdown.set("Select pitch type...")

        tk.Label(tube_input, text="Tube Material:", font=("Arial", 9)).grid(row=6, column=0, sticky="e", padx=5, pady=8)
        self.tube_material_var = tk.StringVar()
        self.tube_material_dropdown = ttk.Combobox(tube_input, textvariable=self.tube_material_var, values=["Carbon Steel", "Stainless Steel 304/316"], state="readonly", width=22, font=("Arial", 9))
        self.tube_material_dropdown.grid(row=6, column=1, sticky="w", padx=5, pady=8)
        self.tube_material_dropdown.set("Select material...")

        tk.Label(tube_input, text="Tube Fouling Coefficient (W/m²·°C):", font=("Arial", 9)).grid(row=7, column=0, sticky="e", padx=5, pady=8)
        self.hfi_var = tk.StringVar(value="5000")
        self.hfi_entry = tk.Entry(tube_input, textvariable=self.hfi_var, width=24, font=("Arial", 9))
        self.hfi_entry.grid(row=7, column=1, sticky="w", padx=5, pady=8)

        # Shell Parameters
        tk.Label(shell_input, text="Shell Type:", font=("Arial", 9)).grid(row=0, column=0, sticky="e", padx=5, pady=8)
        self.shell_type_var = tk.StringVar()
        self.shell_type_dropdown = ttk.Combobox(shell_input, textvariable=self.shell_type_var, values=self.shell_types, state="readonly", width=22, font=("Arial", 9))
        self.shell_type_dropdown.grid(row=0, column=1, sticky="w", padx=5, pady=8)
        self.shell_type_dropdown.set("Select shell type...")

        tk.Label(shell_input, text="Baffle Spacing:", font=("Arial", 9)).grid(row=1, column=0, sticky="e", padx=5, pady=8)
        self.baffle_spacing_var = tk.StringVar()
        self.baffle_spacing_dropdown = ttk.Combobox(shell_input, textvariable=self.baffle_spacing_var, values=["Ds/5", "Ds/4", "Ds/3", "Ds/2", "Ds"], state="readonly", width=22, font=("Arial", 9))
        self.baffle_spacing_dropdown.grid(row=1, column=1, sticky="w", padx=5, pady=8)
        self.baffle_spacing_dropdown.set("Select baffle spacing...")

        # Info label for baffle spacing
        info_label = tk.Label(shell_input, text="Ds = shell inside diameter, B = baffle spacing\nRule of thumb: Ds/5 < B < Ds", font=("Arial", 8), fg="blue", justify="left")
        info_label.grid(row=2, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 5))

        tk.Label(shell_input, text="Baffle Cut (%):", font=("Arial", 9)).grid(row=4, column=0, sticky="e", padx=5, pady=8)
        self.baffle_cut_var = tk.StringVar()
        self.baffle_cut_dropdown = ttk.Combobox(shell_input, textvariable=self.baffle_cut_var, values=[45, 35, 25, 15], state="readonly", width=22, font=("Arial", 9))
        self.baffle_cut_dropdown.grid(row=4, column=1, sticky="w", padx=5, pady=8)
        self.baffle_cut_dropdown.set("Select baffle cut %...")

        tk.Label(shell_input, text="Shell Fouling Coefficient (W/m²·°C):", font=("Arial", 9)).grid(row=5, column=0, sticky="e", padx=5, pady=8)
        self.hfe_var = tk.StringVar(value="5000")
        self.hfe_entry = tk.Entry(shell_input, textvariable=self.hfe_var, width=24, font=("Arial", 9))
        self.hfe_entry.grid(row=5, column=1, sticky="w", padx=5, pady=8)

        # Buttons
        btns = tk.Frame(self.tube_frame)
        btns.pack(pady=10)

        tk.Button(btns, text="Calculate", command=self.calculate_tube_properties, width=20).grid(row=0, column=0, padx=8)
        tk.Button(btns, text="Clear All", command=self.clear_tube_design, width=15).grid(row=0, column=1, padx=8)

        self.tube_results_text = tk.Text(self.tube_frame, height=18, width=95, font=("Courier", 9))
        self.tube_results_text.pack(padx=15, pady=10)

    def update_thickness_options(self, event=None):
        try:
            od = int(self.OD_var.get())
            self.thickness_dropdown["values"] = self.tube_specs[od]
            self.thickness_dropdown.set("Select thickness...")
        except Exception:
            self.thickness_dropdown["values"] = []
            self.thickness_dropdown.set("Select OD first")

    def clear_tube_design(self):
        self.U_var.set("600")
        self.OD_dropdown.set("Select OD...")
        self.thickness_dropdown.set("Select thickness...")
        self.length_dropdown.set("Select length...")
        self.passes_dropdown.set("Select passes...")
        self.thickness_dropdown["values"] = []
        self.shell_type_dropdown.set("Select shell type...")
        self.pitch_type_dropdown.set("Select pitch type...")
        self.baffle_spacing_dropdown.set("Select baffle spacing...")
        self.baffle_cut_var.set("Select baffle cut %...")
        self.tube_material_var.set("Select material...")
        self.hfe_var.set("5000")
        self.hfi_var.set("5000")
        self.tube_results_text.delete(1.0, tk.END)
        self.geom = GeometryState()

    def calculate_tube_properties(self):
        try:
            self.tube_results_text.delete(1.0, tk.END)

            if self.energy.Q_kw is None or self.energy.dTm_C is None:
                messagebox.showwarning("Missing Data", "Please calculate Energy Balance first to obtain Q and ΔTm.")
                return

            U = float(self.U_var.get())
            OD_mm = float(self.OD_var.get())
            thk_mm = float(self.thickness_var.get())
            L_m = float(self.length_var.get())
            n_passes = int(self.passes_var.get())

            if self.geom.U_guess is None:
                self.geom.U_guess = U

            ID_mm = OD_mm - 2.0 * thk_mm
            if ID_mm <= 0:
                raise ValueError("Tube thickness too large: ID <= 0.")

            OD_m = OD_mm / 1000.0
            ID_m = ID_mm / 1000.0

            # Area
            A_m2 = (self.energy.Q_kw * 1000.0) / (U * self.energy.dTm_C)

            # Total tubes
            Nt = round(A_m2 / (np.pi * OD_m * L_m))

            # Tube velocity
            if self.energy.m_tube is None:
                messagebox.showwarning("Missing Data", "Tube-side mass flow (m1) missing from Energy Balance.")
                return

            rho_tube = self.energy.rho_tube if self.energy.rho_tube is not None else 1000.0
            A_int = np.pi * ID_m**2 / 4.0
            u_tube = self.energy.m_tube / (rho_tube * Nt * (A_int / n_passes))

            # Optional shell computations
            shell_type = self.shell_type_var.get()
            pitch_type = self.pitch_type_var.get()
            baffle_spacing = self.baffle_spacing_var.get()

            pitch_m = None
            if pitch_type in self.pitch_types:
                pitch_m = 1.25 * OD_m  # always defined if pitch_type valid (fixes your earlier bug)

            Db_m = None
            Ds_m = None
            B_m = None
            Ae = None
            u_shell = None
            deq_m = None

            # Output
            self._rule(self.tube_results_text, 90, "=")
            self._write(self.tube_results_text, "GEOMETRIC DESIGN")
            self._rule(self.tube_results_text, 90, "=")
            self._write(self.tube_results_text, "")

            self._write(self.tube_results_text, f"  A (heat exchanged area) = Q/(U·ΔTlm) = {A_m2:.4f} m²")
            self._write(self.tube_results_text, "")
            self._write(self.tube_results_text, "Tube side:")
            self._write(self.tube_results_text, f"  Nt (total number of tubes) = {Nt:d} tubes")
            self._write(self.tube_results_text, f"  u_tube (tube side velocity) = {u_tube:.4f} m/s")
            self._write(self.tube_results_text, "")

            # Bundle/shell diameter
            if shell_type in self.shell_types and pitch_type in self.pitch_types:
                K1, n1 = self.get_bundle_constants(pitch_type, n_passes)
                if K1 is not None and n1 is not None:
                    Db_mm = float(round(OD_mm * ((Nt / K1) ** (1.0 / n1))))
                    Db_m = Db_mm / 1000.0
                    clearance_mm = round(self.calculate_clearance_mm(shell_type, Db_m))
                    if clearance_mm is not None:
                        Ds_mm = Db_mm + clearance_mm
                        Ds_m = Ds_mm / 1000.0

                        self._write(self.tube_results_text, "Shell side:")
                        self._write(self.tube_results_text, f"  Db (bundle diameter)= {Db_mm:.2f} mm")
                        self._write(self.tube_results_text, f"  Ds (shell inside diameter)= {Ds_mm:.2f} mm")
                        self._write(self.tube_results_text, f"  Clearance (Ds-Db) = {clearance_mm:.2f} mm")
                        self._write(self.tube_results_text, f"  p (pitch) = {pitch_m:.3f} m")

                        # Baffles and flow area
                        ratio_map = {"Ds/5": 5, "Ds/4": 4, "Ds/3": 3, "Ds/2": 2, "Ds": 1}
                        if baffle_spacing in ratio_map:
                            ratio = ratio_map[baffle_spacing]
                            B_initial_mm = Ds_mm / ratio
                            nb_initial = (L_m * 1000.0) / B_initial_mm - 1.0

                            if ratio == 5:
                                nb_even = int(nb_initial)
                                nb_even = nb_even if nb_even % 2 == 0 else nb_even - 1
                            elif ratio == 1: 
                                nb_even = int(nb_initial)
                                nb_even = nb_even if nb_even % 2 == 0 else nb_even - 1
                            else:
                                nb_even = int(round(nb_initial))
                                nb_even = nb_even if nb_even % 2 == 0 else nb_even - 1
                            nb_even = max(2, nb_even)

                            B_actual_mm = (L_m * 1000.0) / (nb_even + 1)
                            B_min = Ds_mm / 5.0
                            B_max = Ds_mm

                            while B_actual_mm < B_min and nb_even > 2:
                                nb_even -= 2
                                B_actual_mm = (L_m * 1000.0) / (nb_even + 1)
                            while B_actual_mm > B_max and nb_even < 100:
                                nb_even += 2
                                B_actual_mm = (L_m * 1000.0) / (nb_even + 1)

                            # Final check: if still out of bounds, force to nearest valid value
                            if B_actual_mm < B_min:
                                B_actual_mm = B_min
                                nb_even = int(round((L_m * 1000.0) / B_min - 1))
                                nb_even = nb_even if nb_even % 2 == 0 else nb_even - 1
                                nb_even = max(2, nb_even)
                            elif B_actual_mm > B_max:
                                B_actual_mm = B_max
                                nb_even = int(round((L_m * 1000.0) / B_max - 1))
                                nb_even = nb_even if nb_even % 2 == 0 else nb_even - 1
                                nb_even = max(2, nb_even)

                            B_m = B_actual_mm / 1000.0

                            self._write(self.tube_results_text, f"  nb (number of baffles)= {nb_even:d}")
                            self._write(self.tube_results_text, f"  B (baffle spacing)= {B_actual_mm:.2f} mm")

                            # Ae estimate (same structure as your original)
                            Ae = ((pitch_m - OD_m) * Ds_m * B_m) / pitch_m if pitch_m and Ds_m else None
                            if Ae and Ae > 0:
                                if self.energy.m_shell is not None and self.energy.rho_shell is not None:
                                    u_shell = self.energy.m_shell / (self.energy.rho_shell * Ae)
                                    self._write(self.tube_results_text, f"  u_shell (shell side velocity) = {u_shell:.4f} m/s")
                                    # Calculate equivalent diameter for shell side
                                    if pitch_type == "Triangular":
                                        deq_m = 4 * (0.5 * pitch_m * 0.866 * pitch_m - 0.5 * np.pi * (OD_m**2) / 4) / (0.5 * np.pi * OD_m)
                                    else:  # Square
                                        deq_m = 4 * (pitch_m**2 - np.pi * (OD_m**2) / 4) / (np.pi * OD_m)
                                    
                            self._write(self.tube_results_text, "")

            # Store state
            self.geom.OD_m = OD_m
            self.geom.ID_m = ID_m
            self.geom.L_m = L_m
            self.geom.n_passes = n_passes
            self.geom.Nt = Nt
            self.geom.u_tube = u_tube

            self.geom.Db_m = Db_m
            self.geom.Ds_m = Ds_m
            self.geom.pitch_type = pitch_type if pitch_type in self.pitch_types else None
            self.geom.pitch_m = pitch_m
            self.geom.B_m = B_m
            self.geom.Ae_m2 = Ae
            self.geom.u_shell = u_shell

            # Calculate Heat Transfer Coefficients
            self._rule(self.tube_results_text, 90, "=")
            self._write(self.tube_results_text, "HEAT TRANSFER COEFFICIENTS")
            self._rule(self.tube_results_text, 90, "=")
            self._write(self.tube_results_text, "")

            # Tube side HTC
            if self.energy.chem_tube and self.energy.p_tube_bar and self.energy.t_in_tube_C and self.energy.t_out_tube_C:
                tmean_tube = 0.5 * (self.energy.t_in_tube_C + self.energy.t_out_tube_C)
                props_tube = self.fluid_props(self.energy.chem_tube, tmean_tube, self.energy.p_tube_bar)
                rho_tube = self.energy.rho_tube if self.energy.rho_tube is not None else (props_tube.rho if props_tube.rho is not None else 1000.0)

                if props_tube.cp_kjkgk and props_tube.mu and props_tube.k:
                    hi, Re_i, Pr_i = self.calculate_tube_side_htc(
                        u_tube, ID_m, rho_tube, props_tube.mu, props_tube.k, props_tube.cp_kjkgk * 1000.0
                    )

                    if hi and Re_i and Pr_i:
                        self._write(self.tube_results_text, "Tube Side:")
                        self._write(self.tube_results_text, f"  hi = {hi:.2f} W/m²·K, Re = {Re_i:.2f}, Pr = {Pr_i:.3f}")
                        self._write(self.tube_results_text, "")

                        # Shell side HTC
                        if u_shell and self.energy.chem_shell and self.energy.p_shell_bar and self.energy.t_in_shell_C and self.energy.t_out_shell_C:
                            tmean_shell = 0.5 * (self.energy.t_in_shell_C + self.energy.t_out_shell_C)
                            props_shell = self.fluid_props(self.energy.chem_shell, tmean_shell, self.energy.p_shell_bar)
                            rho_shell = self.energy.rho_shell if self.energy.rho_shell is not None else (props_shell.rho if props_shell.rho is not None else 1000.0)

                            if props_shell.cp_kjkgk and props_shell.mu and props_shell.k:
                                baffle_cut = int(self.baffle_cut_var.get())
                                he, Re_o, Pr_o = self.calculate_shell_side_htc(
                                    u_shell, rho_shell, props_shell.mu, props_shell.k, props_shell.cp_kjkgk * 1000.0,
                                    OD_m, pitch_m, pitch_type, baffle_cut
                                )

                                if he and Re_o and Pr_o:
                                    self._write(self.tube_results_text, "Shell Side:")
                                    self._write(self.tube_results_text, f"  he = {he:.2f} W/m²·K, Re = {Re_o:.2f}, Pr = {Pr_o:.3f}")
                                    self._write(self.tube_results_text, "")

                                    # Overall U calculation
                                    material = self.tube_material_var.get()
                                    km = 48.5 if material == "Carbon Steel" else 16.2

                                    hfe = float(self.hfe_var.get())
                                    hfi = float(self.hfi_var.get())

                                    term1 = 1.0 / he
                                    term2 = 1.0 / hfe
                                    term3 = (OD_m * np.log(OD_m / ID_m)) / (2.0 * km)
                                    term4 = (OD_m / ID_m) * (1.0 / hfi)
                                    term5 = (OD_m / ID_m) * (1.0 / hi)

                                    Rtot = term1 + term2 + term3 + term4 + term5
                                    U_calc = 1.0 / Rtot

                                    self._write(self.tube_results_text, "Overall Heat Transfer Coefficient:")
                                    self._write(self.tube_results_text, f"  U_calculated = {U_calc:.2f} W/m²·K")
                                    self._write(self.tube_results_text, f"  U_assumed = {U:.2f} W/m²·K")
                                    
                                    overdesign_pct = (U_calc - U) / U * 100.0
                                    self._write(self.tube_results_text, f"  Overdesign = {overdesign_pct:.2f} %")
                                    self._write(self.tube_results_text, "")       

                                    self._rule(self.tube_results_text, 90, "=")
                                    self._write(self.tube_results_text, "PRESSURE DROPS")
                                    self._rule(self.tube_results_text, 90, "=")
                                    self._write(self.tube_results_text, "")

                                    # Tube side pressure drop
                                    if hi and Re_i and u_tube:
                                        dP_tube, jf_tube = self.calculate_tube_pressure_drop(
                                            Re_i, u_tube, rho_tube, L_m, ID_m, n_passes
                                        )
                                        
                                        if dP_tube is not None and jf_tube is not None:
                                            dP_tube_bar = dP_tube / 100000.0  # Pa to bar
                                            self._write(self.tube_results_text, "Tube Side:")
                                            self._write(self.tube_results_text, f"  ΔP_tube = {dP_tube:.2f} Pa ({dP_tube_bar:.5f} bar)")
                                            self._write(self.tube_results_text, "")
                                        else:
                                            self._write(self.tube_results_text, "Tube Side: Could not calculate pressure drop")
                                            self._write(self.tube_results_text, "")

                                    # Shell side pressure drop
                                    if he and Re_o and u_shell and deq_m:
                                        baffle_cut = int(self.baffle_cut_var.get())
                                        
                                        dP_shell, jf_shell = self.calculate_shell_pressure_drop(
                                            Re_o, u_shell, rho_shell, Ds_m, deq_m, L_m, B_m, baffle_cut
                                        )
                                        
                                        if dP_shell is not None and jf_shell is not None:
                                            dP_shell_bar = dP_shell / 100000.0  # Pa to bar
                                            self._write(self.tube_results_text, "Shell Side:")
                                            self._write(self.tube_results_text, f"  ΔP_shell = {dP_shell:.2f} Pa ({dP_shell_bar:.5f} bar)")
                                        else:
                                            self._write(self.tube_results_text, "Shell Side: Could not calculate pressure drop")
                                            self._write(self.tube_results_text, "")
                                    else:
                                        self._write(self.tube_results_text, "Shell Side: Missing parameters for pressure drop calculation")
                                        self._write(self.tube_results_text, "")

                                else:
                                    self._write(self.tube_results_text, "Shell-side HTC could not be computed.")
                                    self._write(self.tube_results_text, "")
                            else:
                                self._write(self.tube_results_text, "Shell-side properties (Cp/μ/k) missing.")
                                self._write(self.tube_results_text, "")
                        else:
                            self._write(self.tube_results_text, "Shell velocity or shell-side fluid data missing for HTC calculation.")
                            self._write(self.tube_results_text, "")
                    else:
                        self._write(self.tube_results_text, "Tube-side HTC could not be computed.")
                        self._write(self.tube_results_text, "")
                else:
                    self._write(self.tube_results_text, "Tube-side properties (Cp/μ/k) missing.")
                    self._write(self.tube_results_text, "")
            else:
                self._write(self.tube_results_text, "Tube-side fluid data missing for HTC calculation.")
                self._write(self.tube_results_text, "")

        except Exception as e:
            messagebox.showerror("Calculation Error", f"Error: {e}")

    def calculate_tube_side_htc(self, u, d, rho, mu, k, cp_jkgk):
        # Pull L from geometry (keeps your existing call sites unchanged)
        L = getattr(self.geom, "L_m", None)
        if L is None or L <= 0:
            return None, None, None

        Re = rho * u * d / mu if (mu and mu > 0) else None
        Pr = cp_jkgk * mu / k if (k and k > 0 and mu and mu > 0) else None
        if Re is None or Pr is None or Pr <= 0:
            return None, None, None

        # Your old regime logic + Colburn-style approach
        if Re > 10000:
            E = 0.0225 * np.exp(-0.0225 * (np.log(Pr) ** 2))
            St = E * (Re ** -0.205) * (Pr ** -0.505)
            jh = St * (Pr ** 0.67)
            hi = (k / d) * jh * Re * (Pr ** 0.33)

        elif Re < 2000:
            Nu = 1.86 * ((Re * Pr) ** (1.0 / 3.0)) * ((d / L) ** (1.0 / 3.0))
            Nu = max(Nu, 3.5)
            St = Nu / (Re * Pr)
            jh = St * (Pr ** 0.67)
            hi = (k / d) * jh * Re * (Pr ** 0.33)

        else:
            # Transitional: take minimum of laminar-style and turbulent-style
            Nu1 = 1.86 * ((Re * Pr) ** (1.0 / 3.0)) * ((d / L) ** (1.0 / 3.0))
            Nu1 = max(Nu1, 3.5)
            St1 = Nu1 / (Re * Pr)
            jh1 = St1 * (Pr ** 0.67)
            hi1 = (k / d) * jh1 * Re * (Pr ** 0.33)

            E2 = 0.0225 * np.exp(-0.0225 * (np.log(Pr) ** 2))
            St2 = E2 * (Re ** -0.205) * (Pr ** -0.505)
            jh2 = St2 * (Pr ** 0.67)
            hi2 = (k / d) * jh2 * Re * (Pr ** 0.33)

            hi = min(hi1, hi2)

        return hi, Re, Pr

    def calculate_shell_side_htc(self, u_s, rho, mu, k, cp_jkgk, OD_m, pitch_m, pitch_type, baffle_cut):
        if pitch_m is None or OD_m is None or pitch_m <= OD_m:
            return None, None, None

        if pitch_type == "Square":
            deq = (1.27 / OD_m) * (pitch_m**2 - 0.785 * OD_m**2)
        else:  # Triangular
            deq = (1.10 / OD_m) * (pitch_m**2 - 0.917 * OD_m**2)

        Re = rho * u_s * deq / mu if (mu and mu > 0) else None
        Pr = cp_jkgk * mu / k if (k and k > 0 and mu and mu > 0) else None
        if Re is None or Pr is None or Pr <= 0:
            return None, None, None

        if 10 <= Re < 80:
            if baffle_cut == 45:
                a, b = 0.63, 0.58
            elif baffle_cut == 35:
                a, b = 0.64, 0.56
            elif baffle_cut == 25:
                a, b = 0.69, 0.56
            else:  # 15
                a, b = 0.916, 0.60
        elif 80 <= Re < 100000:
            if baffle_cut == 45:
                a, b = 0.386, 0.471
            elif baffle_cut == 35:
                a, b = 0.451, 0.479
            elif baffle_cut == 25:
                a, b = 0.472, 0.474
            else:  # 15
                a, b = 0.512, 0.468
        elif 100000 <= Re <= 1000000:
            if baffle_cut == 45:
                a, b = 0.277, 0.45
            elif baffle_cut == 35:
                a, b = 0.437, 0.477
            elif baffle_cut == 25:
                a, b = 0.377, 0.455
            else:  # 15
                a, b = 0.696, 0.491
        else:
            a, b = 0.472, 0.474  # default

        jh = a * (Re ** (-b))
        Nu = jh * Re * (Pr ** (1.0 / 3.0))
        he = Nu * k / deq

        return he, Re, Pr

    def calculate_tube_pressure_drop(self, Re: float, u_tube: float, rho_tube: float, 
                                 L_m: float, ID_m: float, n_passes: int) -> Tuple[Optional[float], Optional[float]]:
        try:
            # Friction factor based on Reynolds number
            if 10 <= Re < 800:
                jf = 8.2 * (Re ** -1.01)
            elif 800 <= Re <= 1000000:
                jf = 0.047 * (Re ** -0.24)
            else:
                return None, None
            
            # Pressure drop formula
            # ΔP = n_passes * (8*jf*(L/ID) + 2.5) * (ρ*v²/2)
            delta_P = n_passes * (8 * jf * (L_m / ID_m) + 2.5) * ((rho_tube * u_tube**2) / 2)
            
            return delta_P, jf
            
        except Exception:
            return None, None
        
    def calculate_shell_pressure_drop(self, Re: float, u_shell: float, rho_shell: float,
                                  Ds_m: float, deq_m: float, L_m: float, B_m: float,
                                  baffle_cut: int) -> Tuple[Optional[float], Optional[float]]:
        try:
            # Friction factor coefficients for Re between 10 and 300
            jf_coeffs_low_re = {
                15: {"a1": 31.2, "b1": -0.93},   
                25: {"a1": 21.3, "b1": -0.94},  
                35: {"a1": 16.39, "b1": -0.912},  
                45: {"a1": 13.6, "b1": -0.923},   
            }
            
            # Friction factor coefficients for Re between 300 and 1,000,000
            jf_coeffs_high_re = {
                15: {"a1": 0.460, "b1": -0.191},   
                25: {"a1": 0.265, "b1": -0.171},   
                35: {"a1": 0.263, "b1": -0.188},   
                45: {"a1": 0.202, "b1": -0.186},   
            }
            
            # Check if Reynolds number is in valid range
            if Re < 10 or Re > 1000000:
                return None, None
            
            # Check if baffle cut is valid
            if baffle_cut not in jf_coeffs_low_re:
                return None, None
            
            # Select coefficients based on Reynolds number range
            if 10 <= Re < 300:
                a1 = jf_coeffs_low_re[baffle_cut]["a1"]
                b1 = jf_coeffs_low_re[baffle_cut]["b1"]
            elif 300 <= Re <= 1000000:
                a1 = jf_coeffs_high_re[baffle_cut]["a1"]
                b1 = jf_coeffs_high_re[baffle_cut]["b1"]
            else:
                return None, None
            
            # Friction factor: jf = a1 * Re^b1
            jf = a1 * (Re ** b1)
            
            # Pressure drop formula
            # ΔP = 8*jf*(Ds/deq)*(L/B)*(ρ*v²/2)
            delta_P = 8 * jf * (Ds_m / deq_m) * (L_m / B_m) * ((rho_shell * u_shell**2) / 2)
            
            return delta_P, jf
            
        except Exception:
            return None, None

# ----------------------------
# Run
# ----------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = HeatExchangerApp(root)
    root.mainloop()
