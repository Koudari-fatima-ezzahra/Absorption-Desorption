import io
import base64
import math
from flask import Flask, request, render_template_string
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

app = Flask(__name__)


def absorption_crossflow(Gp, Lp, m, Y_in, X_in=0, n_stages=None, Y_target=None):
    if m == 0:
        raise ValueError("Equilibrium constant m cannot be zero.")
    A = Lp / (m * Gp)

    if n_stages is not None and n_stages > 0:
        n = int(n_stages)
        Y_n = Y_in / ((1 + A) ** n)
    elif Y_target is not None and Y_target > 0:
        if Y_target <= 0:
            raise ValueError("Target outlet Y must be positive.")
        n = math.ceil(math.log(Y_in / Y_target) / math.log(1 + A))
        Y_n = Y_in / ((1 + A) ** n)
    else:
        raise ValueError("You must provide either number of stages or target outlet Y.")

    X_list = [X_in]
    Y_list = [Y_in]
    for i in range(1, n + 1):
        X_i = Y_list[i-1] / (m * (1 + A))
        Y_i = Y_list[i-1] / (1 + A)
        X_list.append(X_i)
        Y_list.append(Y_i)

    recovery_rate = (Y_in - Y_n) / Y_in * 100
    total_absorbed = Gp * (Y_in - Y_n)

    return {
        'n_stages': n,
        'A': A,
        'Y_in': Y_in,
        'Y_out': Y_n,
        'X_out': X_list[-1],
        'recovery_rate': recovery_rate,
        'total_absorbed': total_absorbed,
        'stages': list(range(n+1)),
        'X_values': X_list,
        'Y_values': Y_list
    }


def desorption_crossflow(Lp, Gp, m, X_in, Y_in=0, n_stages=None, X_target=None):
    if m == 0:
        raise ValueError("Equilibrium constant m cannot be zero.")
    S = m * Gp / Lp

    if n_stages is not None and n_stages > 0:
        n = int(n_stages)
        X_n = X_in / ((1 + S) ** n)
    elif X_target is not None and X_target > 0:
        if X_target <= 0:
            raise ValueError("Target outlet X must be positive.")
        n = math.ceil(math.log(X_in / X_target) / math.log(1 + S))
        X_n = X_in / ((1 + S) ** n)
    else:
        raise ValueError("You must provide either number of stages or target outlet X.")

    X_list = [X_in]
    Y_list = [Y_in]
    for i in range(1, n + 1):
        X_i = X_list[i-1] / (1 + S)
        Y_i = m * X_i
        X_list.append(X_i)
        Y_list.append(Y_i)

    efficiency = (X_in - X_n) / X_in * 100
    total_stripped = Lp * (X_in - X_n)

    return {
        'n_stages': n,
        'S': S,
        'X_in': X_in,
        'X_out': X_n,
        'Y_out': Y_list[-1],
        'efficiency': efficiency,
        'total_stripped': total_stripped,
        'stages': list(range(n+1)),
        'X_values': X_list,
        'Y_values': Y_list
    }


def plot_absorption(results, m):
    X_vals = results['X_values']
    Y_vals = results['Y_values']
    n = results['n_stages']

    fig, ax = plt.subplots(figsize=(8, 6))
    Xmax = max(X_vals) * 1.1 if max(X_vals) > 0 else 0.1
    X_eq = np.linspace(0, Xmax, 100)
    Y_eq = m * X_eq
    ax.plot(X_eq, Y_eq, 'g-', label="Equilibrium Y* = m X")

    for i in range(1, n+1):
        ax.plot(X_vals[i], Y_vals[i], 'bo', markersize=8)
        ax.text(X_vals[i], Y_vals[i], f' {i}', fontsize=10, verticalalignment='bottom')
        ax.plot([0, X_vals[i]], [Y_vals[i-1], Y_vals[i]], 'b--', linewidth=1, alpha=0.7)

    ax.plot(X_vals[0], Y_vals[0], 'rs', markersize=8, label='Inlet (X0, Y0)')
    ax.set_xlabel('X (liquid)')
    ax.set_ylabel('Y (gas)')
    ax.set_title('McCabe-Thiele Diagram - Cross-current Absorption')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    return image_base64

def plot_desorption(results, m):
    X_vals = results['X_values']
    Y_vals = results['Y_values']
    n = results['n_stages']

    fig, ax = plt.subplots(figsize=(8, 6))
    Xmax = max(X_vals) * 1.1 if max(X_vals) > 0 else 0.1
    X_eq = np.linspace(0, Xmax, 100)
    Y_eq = m * X_eq
    ax.plot(X_eq, Y_eq, 'g-', label="Equilibrium Y* = m X")

    for i in range(1, n+1):
        ax.plot(X_vals[i], Y_vals[i], 'bo', markersize=8)
        ax.text(X_vals[i], Y_vals[i], f' {i}', fontsize=10, verticalalignment='bottom')
        ax.plot([X_vals[i-1], X_vals[i]], [0, Y_vals[i]], 'b--', linewidth=1, alpha=0.7)

    ax.plot(X_vals[0], 0, 'rs', markersize=8, label='Liquid inlet (X0, 0)')
    ax.set_xlabel('X (liquid)')
    ax.set_ylabel('Y (gas)')
    ax.set_title('McCabe-Thiele Diagram - Cross-current Desorption')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    return image_base64


INDEX_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>StageSep - Absorption & Desorption</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #f5f9ff;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        .container {
            max-width: 1100px;
            width: 100%;
        }
        .header {
            text-align: center;
            margin-bottom: 40px;
        }
        .header h1 {
            font-size: 3.2rem;
            font-weight: 600;
            color: #003366;
            letter-spacing: -0.5px;
        }
        .header .subtitle {
            font-size: 1.2rem;
            color: #336699;
            margin-top: 5px;
        }
        .card-grid {
            display: flex;
            gap: 30px;
            justify-content: center;
            flex-wrap: wrap;
        }
        .card {
            background: white;
            border-radius: 20px;
            box-shadow: 0 10px 30px rgba(0,51,102,0.15);
            padding: 35px 30px;
            width: 380px;
            transition: transform 0.2s;
        }
        .card:hover {
            transform: translateY(-5px);
        }
        .card h2 {
            font-size: 2rem;
            color: #003366;
            margin-bottom: 15px;
            font-weight: 600;
        }
        .card p {
            color: #336699;
            line-height: 1.5;
            margin-bottom: 25px;
            font-size: 1rem;
        }
        .card ul {
            list-style: none;
            margin-bottom: 30px;
            color: #336699;
        }
        .card li {
            margin-bottom: 8px;
            display: flex;
            align-items: center;
        }
        .card li::before {
            content: "✓";
            color: #003366;
            font-weight: bold;
            margin-right: 10px;
        }
        .btn {
            background: #003366;
            color: white;
            border: none;
            padding: 12px 30px;
            font-size: 1.1rem;
            border-radius: 30px;
            cursor: pointer;
            font-weight: 500;
            transition: background 0.2s;
            text-decoration: none;
            display: inline-block;
            box-shadow: 0 4px 10px rgba(0,51,102,0.2);
        }
        .btn:hover {
            background: #004080;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Absorption / Desorption </h1>
            <div class="subtitle">Stage Separation Calculator</div>
        </div>
        <div class="card-grid">
            <div class="card">
                <h2> Absorption</h2>
                <p>Gas treatment with fresh solvent at each stage. Calculate stages to achieve desired outlet concentration.</p>
                <ul>
                    <li>McCabe-Thiele construction</li>
                    <li>Stage or target mode</li>
                    <li>Recovery rate & quantities</li>
                </ul>
                <a href="/absorption" class="btn">Launch Calculator →</a>
            </div>
            <div class="card">
                <h2> Desorption</h2>
                <p>Liquid stripping with fresh gas at each stage. Determine stages for required liquid purification.</p>
                <ul>
                    <li>Stripping factor analysis</li>
                    <li>Flexible target specification</li>
                    <li>Interactive visualization</li>
                </ul>
                <a href="/desorption" class="btn">Launch Calculator →</a>
            </div>
        </div>
    </div>
</body>
</html>
"""

ABSORPTION_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>StageSep - Absorption</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #f5f9ff;
            padding: 30px 20px;
            display: flex;
            justify-content: center;
        }
        .container {
            max-width: 700px;
            width: 100%;
        }
        .back-link {
            display: inline-block;
            margin-bottom: 20px;
            color: #336699;
            text-decoration: none;
            font-size: 1rem;
        }
        .back-link:hover {
            text-decoration: underline;
        }
        .card {
            background: white;
            border-radius: 25px;
            box-shadow: 0 10px 30px rgba(0,51,102,0.15);
            padding: 35px;
            margin-bottom: 30px;
        }
        h1 {
            color: #003366;
            font-size: 2.2rem;
            margin-bottom: 30px;
            font-weight: 600;
        }
        .form-group {
            margin-bottom: 25px;
        }
        .form-group label {
            display: block;
            font-weight: 600;
            color: #003366;
            margin-bottom: 8px;
            font-size: 1rem;
        }
        .form-group input {
            width: 100%;
            padding: 12px 15px;
            border: 2px solid #d0e0f0;
            border-radius: 12px;
            font-size: 1rem;
            transition: border 0.2s;
            background: #fafcff;
        }
        .form-group input:focus {
            border-color: #003366;
            outline: none;
        }
        .mode-section {
            background: #e9f0f9;
            border-radius: 18px;
            padding: 25px;
            margin: 30px 0;
        }
        .mode-title {
            font-weight: 700;
            color: #003366;
            margin-bottom: 20px;
            font-size: 1.2rem;
        }
        .radio-group {
            display: flex;
            gap: 40px;
            margin-bottom: 25px;
        }
        .radio-group label {
            display: flex;
            align-items: center;
            gap: 8px;
            color: #003366;
            font-weight: 500;
            cursor: pointer;
        }
        .radio-group input[type="radio"] {
            accent-color: #003366;
            width: 18px;
            height: 18px;
        }
        .conditional-input {
            display: none;
        }
        .conditional-input.active {
            display: block;
        }
        .button-group {
            display: flex;
            gap: 15px;
            margin-top: 20px;
        }
        .btn {
            background: #003366;
            color: white;
            border: none;
            padding: 12px 35px;
            font-size: 1.1rem;
            border-radius: 30px;
            cursor: pointer;
            font-weight: 500;
            transition: background 0.2s;
            box-shadow: 0 4px 10px rgba(0,51,102,0.2);
        }
        .btn:hover {
            background: #004080;
        }
        .btn-secondary {
            background: white;
            color: #003366;
            border: 2px solid #003366;
            box-shadow: none;
        }
        .btn-secondary:hover {
            background: #e6f0fa;
        }
        .error {
            background: #ffe6e6;
            color: #cc0000;
            padding: 15px;
            border-radius: 12px;
            margin: 20px 0;
            border-left: 5px solid #cc0000;
        }
        .results {
            margin-top: 30px;
        }
        .plot-container {
            text-align: center;
            margin: 30px 0;
        }
        .plot-container img {
            max-width: 100%;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        .summary {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 20px;
            background: #e9f0f9;
            padding: 25px;
            border-radius: 18px;
            margin: 30px 0;
        }
        .summary-item {
            text-align: center;
        }
        .summary-item .label {
            font-weight: 600;
            color: #336699;
            font-size: 0.9rem;
        }
        .summary-item .value {
            font-size: 1.8rem;
            color: #003366;
            font-weight: 700;
            line-height: 1.2;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 5px 15px rgba(0,0,0,0.05);
        }
        th {
            background: #003366;
            color: white;
            padding: 12px;
            font-weight: 600;
        }
        td {
            padding: 10px;
            text-align: center;
            border-bottom: 1px solid #d0e0f0;
            background: white;
        }
        tr:last-child td {
            border-bottom: none;
        }
        .footer-note {
            text-align: center;
            margin-top: 20px;
            color: #99aabb;
            font-size: 0.8rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <a href="/" class="back-link">← Back to Home</a>
        <div class="card">
            <h1> Cross-current Absorption</h1>
            <form method="POST" id="calcForm">
                <div class="form-group">
                    <label>Gas carrier flow rate ( G' ,{mol/h})</label>
                    <input type="number" step="any" name="Gp"  required>
                </div>
                <div class="form-group">
                    <label>Solvent flow per stage ( L' ,{mol/h})</label>
                    <input type="number" step="any" name="Lp"  required>
                </div>
                <div class="form-group">
                    <label>Inlet gas composition ( Y_0 , {mole ratio})</label>
                    <input type="number" step="any" name="Y_in"  required>
                </div>
                <div class="form-group">
                    <label>Equilibrium constant ( m , (Y* = m*X) )</label>
                    <input type="number" step="any" name="m"  required>
                </div>

                <div class="mode-section">
                    <div class="mode-title">Calculation mode</div>
                    <div class="radio-group">
                        <label>
                            <input type="radio" name="mode" value="stages" checked onclick="toggleMode()"> Specify stages
                        </label>
                        <label>
                            <input type="radio" name="mode" value="target" onclick="toggleMode()"> Target outlet Y
                        </label>
                    </div>

                    <div id="stages-input" class="conditional-input active">
                        <div class="form-group" style="margin-bottom: 0;">
                            <label>Number of stages N</label>
                            <input type="number" step="1" name="n_stages" >
                        </div>
                    </div>

                    <div id="target-input" class="conditional-input">
                        <div class="form-group" style="margin-bottom: 0;">
                            <label>Target outlet Y</label>
                            <input type="number" step="any" name="Y_target" placeholder="e.g. 0.01">
                        </div>
                    </div>
                </div>

                <div class="button-group">
                    <button type="submit" class="btn">Calculate</button>
                    <button type="button" class="btn btn-secondary" onclick="resetForm()">Reset</button>
                </div>
            </form>
        </div>

        <script>
            function toggleMode() {
                const mode = document.querySelector('input[name="mode"]:checked').value;
                const stagesDiv = document.getElementById('stages-input');
                const targetDiv = document.getElementById('target-input');
                if (mode === 'stages') {
                    stagesDiv.classList.add('active');
                    targetDiv.classList.remove('active');
                } else {
                    stagesDiv.classList.remove('active');
                    targetDiv.classList.add('active');
                }
            }
            function resetForm() {
                document.getElementById('calcForm').reset();
                document.querySelector('input[name="mode"][value="stages"]').checked = true;
                toggleMode();
            }
            window.onload = toggleMode;
        </script>

        {% if error %}
            <div class="error">{{ error }}</div>
        {% endif %}

        {% if results %}
            <div class="card results">
                <h2>Results</h2>
                <div class="summary">
                    <div class="summary-item">
                        <span class="label">Factor A = L'/(mG')</span>
                        <span class="value">{{ "%.3f"|format(results.A) }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">Stages</span>
                        <span class="value">{{ results.n_stages }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">Y<sub>in</sub></span>
                        <span class="value">{{ "%.4f"|format(results.Y_in) }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">Y<sub>out</sub></span>
                        <span class="value">{{ "%.4f"|format(results.Y_out) }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">X<sub>out</sub></span>
                        <span class="value">{{ "%.4f"|format(results.X_out) }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">Recovery</span>
                        <span class="value">{{ "%.1f"|format(results.recovery_rate) }}%</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">Absorbed</span>
                        <span class="value">{{ "%.2f"|format(results.total_absorbed) }} mol/h</span>
                    </div>
                </div>

                <div class="plot-container">
                    <img src="data:image/png;base64,{{ plot_url }}" alt="McCabe-Thiele Diagram">
                </div>

                <h3>Stage-by-stage compositions</h3>
                <table>
                    <thead>
                        <tr><th>Stage</th><th>X (liquid out)</th><th>Y (gas out)</th></tr>
                    </thead>
                    <tbody>
                        {% for stage in stage_data %}
                        <tr>
                            <td>{{ stage.stage }}</td>
                            <td>{{ stage.X }}</td>
                            <td>{{ stage.Y }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

DESORPTION_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>StageSep - Desorption</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #f5f9ff;
            padding: 30px 20px;
            display: flex;
            justify-content: center;
        }
        .container {
            max-width: 700px;
            width: 100%;
        }
        .back-link {
            display: inline-block;
            margin-bottom: 20px;
            color: #336699;
            text-decoration: none;
            font-size: 1rem;
        }
        .back-link:hover {
            text-decoration: underline;
        }
        .card {
            background: white;
            border-radius: 25px;
            box-shadow: 0 10px 30px rgba(0,51,102,0.15);
            padding: 35px;
            margin-bottom: 30px;
        }
        h1 {
            color: #003366;
            font-size: 2.2rem;
            margin-bottom: 30px;
            font-weight: 600;
        }
        .form-group {
            margin-bottom: 25px;
        }
        .form-group label {
            display: block;
            font-weight: 600;
            color: #003366;
            margin-bottom: 8px;
            font-size: 1rem;
        }
        .form-group input {
            width: 100%;
            padding: 12px 15px;
            border: 2px solid #d0e0f0;
            border-radius: 12px;
            font-size: 1rem;
            transition: border 0.2s;
            background: #fafcff;
        }
        .form-group input:focus {
            border-color: #003366;
            outline: none;
        }
        .mode-section {
            background: #e9f0f9;
            border-radius: 18px;
            padding: 25px;
            margin: 30px 0;
        }
        .mode-title {
            font-weight: 700;
            color: #003366;
            margin-bottom: 20px;
            font-size: 1.2rem;
        }
        .radio-group {
            display: flex;
            gap: 40px;
            margin-bottom: 25px;
        }
        .radio-group label {
            display: flex;
            align-items: center;
            gap: 8px;
            color: #003366;
            font-weight: 500;
            cursor: pointer;
        }
        .radio-group input[type="radio"] {
            accent-color: #003366;
            width: 18px;
            height: 18px;
        }
        .conditional-input {
            display: none;
        }
        .conditional-input.active {
            display: block;
        }
        .button-group {
            display: flex;
            gap: 15px;
            margin-top: 20px;
        }
        .btn {
            background: #003366;
            color: white;
            border: none;
            padding: 12px 35px;
            font-size: 1.1rem;
            border-radius: 30px;
            cursor: pointer;
            font-weight: 500;
            transition: background 0.2s;
            box-shadow: 0 4px 10px rgba(0,51,102,0.2);
        }
        .btn:hover {
            background: #004080;
        }
        .btn-secondary {
            background: white;
            color: #003366;
            border: 2px solid #003366;
            box-shadow: none;
        }
        .btn-secondary:hover {
            background: #e6f0fa;
        }
        .error {
            background: #ffe6e6;
            color: #cc0000;
            padding: 15px;
            border-radius: 12px;
            margin: 20px 0;
            border-left: 5px solid #cc0000;
        }
        .results {
            margin-top: 30px;
        }
        .plot-container {
            text-align: center;
            margin: 30px 0;
        }
        .plot-container img {
            max-width: 100%;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        .summary {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 20px;
            background: #e9f0f9;
            padding: 25px;
            border-radius: 18px;
            margin: 30px 0;
        }
        .summary-item {
            text-align: center;
        }
        .summary-item .label {
            font-weight: 600;
            color: #336699;
            font-size: 0.9rem;
        }
        .summary-item .value {
            font-size: 1.8rem;
            color: #003366;
            font-weight: 700;
            line-height: 1.2;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 5px 15px rgba(0,0,0,0.05);
        }
        th {
            background: #003366;
            color: white;
            padding: 12px;
            font-weight: 600;
        }
        td {
            padding: 10px;
            text-align: center;
            border-bottom: 1px solid #d0e0f0;
            background: white;
        }
        tr:last-child td {
            border-bottom: none;
        }
        .footer-note {
            text-align: center;
            margin-top: 20px;
            color: #99aabb;
            font-size: 0.8rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <a href="/" class="back-link">← Back to Home</a>
        <div class="card">
            <h1> Cross-current Desorption</h1>
            <form method="POST" id="calcForm">
                <div class="form-group">
                    <label>Liquid flow rate ( L', {mol/h})</label>
                    <input type="number" step="any" name="Lp"  required>
                </div>
                <div class="form-group">
                    <label>Gas flow per stage ( G',{mol/h})</label>
                    <input type="number" step="any" name="Gp" required>
                </div>
                <div class="form-group">
                    <label>Inlet liquid composition ( X_0 ,{mole ratio})</label>
                    <input type="number" step="any" name="X_in"  required>
                </div>
                <div class="form-group">
                    <label>Equilibrium constant ( m ,(Y* = m*X))</label>
                    <input type="number" step="any" name="m"  required>
                </div>

                <div class="mode-section">
                    <div class="mode-title">Calculation mode</div>
                    <div class="radio-group">
                        <label>
                            <input type="radio" name="mode" value="stages" checked onclick="toggleMode()"> Specify stages
                        </label>
                        <label>
                            <input type="radio" name="mode" value="target" onclick="toggleMode()"> Target outlet X
                        </label>
                    </div>

                    <div id="stages-input" class="conditional-input active">
                        <div class="form-group" style="margin-bottom: 0;">
                            <label>Number of stages N</label>
                            <input type="number" step="1" name="n_stages" >
                        </div>
                    </div>

                    <div id="target-input" class="conditional-input">
                        <div class="form-group" style="margin-bottom: 0;">
                            <label>Target outlet X</label>
                            <input type="number" step="any" name="X_target" placeholder="e.g. 0.004">
                        </div>
                    </div>
                </div>

                <div class="button-group">
                    <button type="submit" class="btn">Calculate</button>
                    <button type="button" class="btn btn-secondary" onclick="resetForm()">Reset</button>
                </div>
            </form>
        </div>

        <script>
            function toggleMode() {
                const mode = document.querySelector('input[name="mode"]:checked').value;
                const stagesDiv = document.getElementById('stages-input');
                const targetDiv = document.getElementById('target-input');
                if (mode === 'stages') {
                    stagesDiv.classList.add('active');
                    targetDiv.classList.remove('active');
                } else {
                    stagesDiv.classList.remove('active');
                    targetDiv.classList.add('active');
                }
            }
            function resetForm() {
                document.getElementById('calcForm').reset();
                document.querySelector('input[name="mode"][value="stages"]').checked = true;
                toggleMode();
            }
            window.onload = toggleMode;
        </script>

        {% if error %}
            <div class="error">{{ error }}</div>
        {% endif %}

        {% if results %}
            <div class="card results">
                <h2>Results</h2>
                <div class="summary">
                    <div class="summary-item">
                        <span class="label">Factor S = mG'/L'</span>
                        <span class="value">{{ "%.3f"|format(results.S) }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">Stages</span>
                        <span class="value">{{ results.n_stages }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">X<sub>in</sub></span>
                        <span class="value">{{ "%.4f"|format(results.X_in) }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">X<sub>out</sub></span>
                        <span class="value">{{ "%.4f"|format(results.X_out) }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">Y<sub>out</sub></span>
                        <span class="value">{{ "%.4f"|format(results.Y_out) }}</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">Removal</span>
                        <span class="value">{{ "%.1f"|format(results.efficiency) }}%</span>
                    </div>
                    <div class="summary-item">
                        <span class="label">Stripped</span>
                        <span class="value">{{ "%.2f"|format(results.total_stripped) }} mol/h</span>
                    </div>
                </div>

                <div class="plot-container">
                    <img src="data:image/png;base64,{{ plot_url }}" alt="McCabe-Thiele Diagram">
                </div>

                <h3>Stage-by-stage compositions</h3>
                <table>
                    <thead>
                        <tr><th>Stage</th><th>X (liquid out)</th><th>Y (gas out)</th></tr>
                    </thead>
                    <tbody>
                        {% for stage in stage_data %}
                        <tr>
                            <td>{{ stage.stage }}</td>
                            <td>{{ stage.X }}</td>
                            <td>{{ stage.Y }}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(INDEX_TEMPLATE)

@app.route('/absorption', methods=['GET', 'POST'])
def absorption():
    if request.method == 'POST':
        try:
            Gp = float(request.form['Gp'])
            Lp = float(request.form['Lp'])
            m = float(request.form['m'])
            Y_in = float(request.form['Y_in'])
            mode = request.form.get('mode', 'stages')
            n_stages = None
            Y_target = None
            if mode == 'stages':
                n_stages = int(request.form['n_stages']) if request.form.get('n_stages') else None
            else:
                Y_target = float(request.form['Y_target']) if request.form.get('Y_target') else None

            results = absorption_crossflow(Gp, Lp, m, Y_in, 0, n_stages, Y_target)
            img = plot_absorption(results, m)

            stage_data = []
            for i in range(1, results['n_stages']+1):
                stage_data.append({
                    'stage': i,
                    'X': f"{results['X_values'][i]:.4f}",
                    'Y': f"{results['Y_values'][i]:.4f}"
                })

            return render_template_string(ABSORPTION_TEMPLATE,
                                          results=results,
                                          stage_data=stage_data,
                                          plot_url=img,
                                          error=None)
        except Exception as e:
            return render_template_string(ABSORPTION_TEMPLATE, error=str(e))
    return render_template_string(ABSORPTION_TEMPLATE)

@app.route('/desorption', methods=['GET', 'POST'])
def desorption():
    if request.method == 'POST':
        try:
            Lp = float(request.form['Lp'])
            Gp = float(request.form['Gp'])
            m = float(request.form['m'])
            X_in = float(request.form['X_in'])
            mode = request.form.get('mode', 'stages')
            n_stages = None
            X_target = None
            if mode == 'stages':
                n_stages = int(request.form['n_stages']) if request.form.get('n_stages') else None
            else:
                X_target = float(request.form['X_target']) if request.form.get('X_target') else None

            results = desorption_crossflow(Lp, Gp, m, X_in, 0, n_stages, X_target)
            img = plot_desorption(results, m)

            stage_data = []
            for i in range(1, results['n_stages']+1):
                stage_data.append({
                    'stage': i,
                    'X': f"{results['X_values'][i]:.4f}",
                    'Y': f"{results['Y_values'][i]:.4f}"
                })

            return render_template_string(DESORPTION_TEMPLATE,
                                          results=results,
                                          stage_data=stage_data,
                                          plot_url=img,
                                          error=None)
        except Exception as e:
            return render_template_string(DESORPTION_TEMPLATE, error=str(e))
    return render_template_string(DESORPTION_TEMPLATE)

if __name__ == '__main__':
    app.run(debug=True)