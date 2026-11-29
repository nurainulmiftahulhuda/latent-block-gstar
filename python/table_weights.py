import json, numpy as np
W = np.load("../output/W_post.npz", allow_pickle=True); Wb, A = W["Wbar"], W["A"]; names = list(W["names"])
z = np.array(json.load(open("../output/kalbar_final_K2.json"))["zhat"])
short = {"Bengkayang":"BKY","Kapuas Hulu":"KPH","Kayong Utara":"KKU","Ketapang":"KTP","Kota Pontianak":"PTK",
 "Kota Singkawang":"SKW","Kubu Raya":"KKR","Landak":"LDK","Melawi":"MLW","Mempawah":"MPW","Sambas":"SBS",
 "Sanggau":"SGU","Sekadau":"SKD","Sintang":"STG"}
o = np.r_[np.where(z==0)[0], np.where(z==1)[0]]; n1=(z==0).sum()
L = [r"\begin{table}[ht]", r"\centering",
 r"\caption{Posterior mean of the spatial weight matrix $\mathbf W(\mathbf z)$, averaged over the posterior draws of $\mathbf z$ and $\boldsymbol\Theta$. Row $i$ gives the weights district $i$ assigns to the lagged FRP of its neighbours and sums to one; a dash marks non-adjacent pairs. Districts are ordered by block (block~1 first). BKY Bengkayang, KKR Kubu Raya, KKU Kayong Utara, KPH Kapuas Hulu, KTP Ketapang, LDK Landak, MLW Melawi, MPW Mempawah, PTK Kota Pontianak, SBS Sambas, SGU Sanggau, SKD Sekadau, SKW Kota Singkawang, STG Sintang.}",
 r"\label{tab:app_W}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
 r"\begin{tabular}{l" + "c"*n1 + "|" + "c"*(14-n1) + "}", r"\toprule",
 " & " + " & ".join(short[names[j]] for j in o) + r"\\", r"\midrule"]
for a, i in enumerate(o):
    if a == n1: L.append(r"\midrule")
    L.append(short[names[i]] + " & " + " & ".join(f"{Wb[i,j]:.2f}" if A[i,j] else "--" for j in o) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open("../output/table_weights.tex","w").write("\n".join(L)+"\n")
# plug-in for comparison
th=json.load(open("../output/kalbar_final_K2.json"))["theta"]["mean"]; T=np.array([[0,th[0]],[th[1],0]])
E=A*np.exp(T[z][:,z]); Wp=E/E.sum(1,keepdims=True); print("max |plugin-postmean|",np.abs(Wp-Wb).max())
W0=W["W0"]; i=names.index("Kubu Raya"); print(dict((short[names[j]],(round(Wb[i,j],2),round(W0[i,j],2))) for j in range(14) if A[i,j]))
