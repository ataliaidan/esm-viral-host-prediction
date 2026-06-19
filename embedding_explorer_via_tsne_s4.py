import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse 
import numpy as np
import math 
import os
from sklearn.manifold import TSNE


def plot_by_years_combined(df, output_path): 
    '''
    Generates a t-SNE scatter plot visualizing 
    Influenza HA embeddings across years using color gradients.

    Args:
        df (pd.DataFrame): DataFrame containing 'tsne_1', 'tsne_2', 'year', and 'host'.
        output_path (str): File path to save the generated plot.
    '''
    plt.figure(figsize=(18, 10))
    
    # ----- Create a color map for each Host and year -----
    unique_years = sorted(df['year'].unique())
    unique_hosts = sorted(df['host'].unique())

    # Define a list of color gradients to use for different hosts
    palette_names = ["Reds", "Blues", "Greens", "Purples", "Oranges", "Greys"]
    # Map each host to a specific palette
    host_palettes = {
        host: sns.color_palette(palette_names[i % len(palette_names)], len(unique_years))
        for i, host in enumerate(unique_hosts)
    }
    
    # ----- Plot year by year to maintain the specific gradient per host -----
    for i, year in enumerate(unique_years):
        year_df = df[df["year"] == year]
        
        for host in unique_hosts:
            host_year_data = year_df[year_df["host"] == host]
        
            if not host_year_data.empty:
                plt.scatter(
                    host_year_data["tsne_1"], host_year_data["tsne_2"],
                    color=host_palettes[host][i], label=f'{host} {int(year)}', 
                    alpha=0.6, s=40, edgecolors="none"
                )

    plt.title(f't-SNE Visualization of Influenza HA Embeddings by Host and Year', fontweight="bold")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    
    # Legend management
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", ncol=len(unique_hosts)) #fontsize="small"
    
    plt.tight_layout()
    plt.grid(True, alpha=0.1)

    plt.savefig(output_path, dpi=300)
    print(f"Evolutionary plot saved to {output_path}")



def plot_yearly_grid(df, output_path):
    '''
    Generates grid of t-SNE plots visualizing 
    Influenza HA embeddings for each year using color gradients 

    Args:
        df (pd.DataFrame): DataFrame containing 'tsne_1', 'tsne_2', 'year', and 'host'.
        output_path (str): File path to save the generated plot.
    '''

    unique_years = sorted(df["year"].unique())
    unique_hosts = sorted(df["host"].unique())
    n_years = len(unique_years)

    if n_years == 0:
        print("Warning: No unique years found in the data. Skipping plot generation.")
        return

    # Automatic Layout Calculation
    n_cols = math.ceil(math.sqrt(n_years))
    n_rows = math.ceil(n_years / n_cols)


    # Initialize figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows), 
                             sharex=True, sharey=True)  
    if n_years == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    # ----- Create a color map for each Host and year -----
    # Define a list of color gradients to use for different hosts 
    palette_names = ["Reds", "Blues", "Greens", "Purples", "Oranges", "Greys"]
    # Map each host to a specific palette
    host_palettes = {
        host: sns.color_palette(palette_names[i % len(palette_names)], n_years)
        for i, host in enumerate(unique_hosts)
    }

    # ----- Plot each year's data -----
    i = 0
    for i, year in enumerate(unique_years):
        ax = axes[i] # Select the i-th subplot
        year_df = df[df["year"] == year]
        
        for host in unique_hosts:
            host_year_data = year_df[year_df["host"] == host]
            if not host_year_data.empty:
                ax.scatter(
                    host_year_data["tsne_1"], host_year_data["tsne_2"],
                    color=host_palettes[host][i], 
                    alpha=0.6, s=30, label=host,
                    edgecolors="none"
                )

        ax.set_title(f'Year: {int(year)}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.1)

    # Clean up empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    # Common labels and title for the figure
    fig.suptitle(f't-SNE Visualization of Influenza HA Embeddings for Each Year',y=0.98, fontsize=20,
                  fontweight='bold')
    fig.text(0.5, 0.01, "t-SNE Component 1", ha="center", fontsize=16)
    fig.text(0.01, 0.5, "t-SNE Component 2", va="center", rotation="vertical", fontsize=16)

    '''
    # Unified legend logic: pull labels from the first axes that has data
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break            
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.95), fontsize=14)
    '''

    plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.96])
    plt.savefig(output_path, dpi=300)
    print(f"General grid plot saved to {output_path}") 



def main():
    parser = argparse.ArgumentParser(description="Run t-SNE from saved embeddings")
    parser.add_argument("--embeddings_path", default="embeddings/mean_embeddings_results.parquet", help="Path to mean embeddings dataset")
    parser.add_argument("--perplexity", type=int, default=50)
    parser.add_argument("--results_dir", default="results", help="Directory to save t-SNE coordinate CSV")  
    parser.add_argument("--figures_dir", default="figures", help="Directory to save t-SNE figures")  

    args = parser.parse_args()

    # Load Data 
    embeddings_ds = pd.read_parquet(args.embeddings_path)
    mean_embedding = np.stack(embeddings_ds["mean_embedding"].values)

    # Apply t-SNE to reduce the dimensionality to 2D
    print(f"Running t-SNE on {mean_embedding.shape[0]} sequences...")
    tsne = TSNE(n_components=2, perplexity=args.perplexity, random_state=42, init='pca', n_jobs=-1)
    tsne_results = tsne.fit_transform(mean_embedding)
    embeddings_ds['tsne_1'] = tsne_results[:, 0]
    embeddings_ds['tsne_2'] = tsne_results[:, 1]
    embeddings_ds = embeddings_ds[["id", "host", "year", "tsne_1", "tsne_2"]].copy()
    
    results_dir = args.results_dir  
    figures_dir = args.figures_dir  
    os.makedirs(results_dir, exist_ok=True)  
    os.makedirs(figures_dir, exist_ok=True)  

    tsne_csv_path = os.path.join(  
        results_dir,  
        f"tsne_coordinates_perplexity_{args.perplexity}.csv"  
    )  

    tsne_years_combined_fig_path = os.path.join(  
        figures_dir,  
        f"tsne_combined_perplexity_{args.perplexity}.png"  
    )  

    tsne_year_grid_fig_path = os.path.join(  
        figures_dir,  
        f"tsne_year_grid_perplexity_{args.perplexity}.png"  
    )  
    
    embeddings_ds.to_csv(tsne_csv_path, index=False)  
    print(f"Saved t-SNE coordinates to {tsne_csv_path}")  
    
    # Get t-SNE plots
    plot_by_years_combined(embeddings_ds, tsne_years_combined_fig_path)
    plot_yearly_grid(embeddings_ds, tsne_year_grid_fig_path)
    

if __name__ == "__main__":
    main()