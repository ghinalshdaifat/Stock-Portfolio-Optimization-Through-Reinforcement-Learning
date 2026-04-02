import json
import os

def extract_and_append_plots():
    with open("main.ipynb", "r") as f:
        nb = json.load(f)
        
    plot_codes = []
    plot_idx = 1
    
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if ("plt." in src or "ax." in src or "sns." in src) and "import " not in src:
                # We need to process this block
                formatted = []
                for line in src.split("\n"):
                    if "plt.show()" in line:
                        formatted.append(f"    plt.savefig(os.path.join(SAVE_DIR, 'plots', f'plot_{plot_idx}.png'))")
                        formatted.append("    plt.close()")
                        plot_idx += 1
                    else:
                        formatted.append(f"    {line}")
                plot_codes.append("\n".join(formatted))

    # Output to insert into main.py
    code_to_insert = """
    print("\\n--- 8. Generating Plots from Notebook ---")
    os.makedirs(os.path.join(SAVE_DIR, "plots"), exist_ok=True)
    import seaborn as sns
    sns.set_theme(style="darkgrid", palette="muted")
    plt.rcParams["figure.figsize"] = (14, 5)
    
    # We need raw datasets for some plots
    raw_df = datasets_raw[FOCUS_TICKER]["df"]
    raw_df_fund = datasets_fund_raw[FOCUS_TICKER]["df"]
    
""" + "\n".join(plot_codes)

    with open("main.py", "r") as f:
        content = f.read()

    # Find the end of main() function
    target = "    print(\"\\nData export fully completed!\")"
    if target in content and "--- 8. Generating Plots from Notebook ---" not in content:
        content = content.replace(target, code_to_insert + "\n" + target)
        with open("main.py", "w") as f:
            f.write(content)
        print("Successfully patched main.py with plots from notebook.")
    else:
        print("Already patched or couldn't find the insertion point.")

if __name__ == "__main__":
    extract_and_append_plots()