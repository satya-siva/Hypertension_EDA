from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import chi2_contingency, mannwhitneyu

st.set_page_config(page_title='Hypertension Data Explorer', page_icon='🩺', layout='wide')
ROOT=Path(__file__).parent / "hypertension_cleaned_data.csv"
#ROOT = Path(__file__).parent
NUM = ['Age','BMI','Waist_Circumference_cm','Sleep_Hours','Creatinine_mg_dL','Fasting_Glucose_mg_dL','Cholesterol_mg_dL','Systolic_BP_mmHg','Diastolic_BP_mmHg']
ORDER = {'Age_Group':['18-30','31-40','41-50','51-60','60+'],'Gender':['Female','Male'],'BMI_Category':['Underweight','Normal','Overweight','Obese'],'Salt_Intake':['Low','Normal','High','Very High'],'Physical_Activity':['Sedentary','Light','Moderate','Active'],'Smoking_Status':['Never','Former','Current'],'Alcohol_Consumption':['Occasional','Moderate','Heavy','Not Reported'],'Stress_Level':['Low','Moderate','High','Very High'],'Family_History_HTN':['No','Yes'],'Hypertension':['No','Yes'],'BP_Category':['Normal','Elevated','Stage 1 Hypertension','Stage 2 Hypertension']}
LABEL = {c:c.replace('_',' ') for c in ORDER}
LABEL.update(dict(zip(NUM,['Age (years)','BMI (kg/m²)','Waist circumference (cm)','Sleep duration (hours)','Creatinine (mg/dL)','Fasting glucose (mg/dL)','Cholesterol (mg/dL)','Systolic BP (mmHg)','Diastolic BP (mmHg)'])))
LABEL['Age_Group']='Age group (years)'; LABEL['Family_History_HTN']='Family history of hypertension'
COLORS={'No':'#4C78A8','Yes':'#C44E52'}
LIFESTYLE=['Physical_Activity','Salt_Intake','Smoking_Status','Alcohol_Consumption','Stress_Level']
CLINICAL=['BMI','Waist_Circumference_cm','Fasting_Glucose_mg_dL','Cholesterol_mg_dL']
LIMIT='Observed, unadjusted associations in these records only; confounding and imputation may influence findings. Not causal or diagnostic.'

@st.cache_data
def read_csv(source):
    return pd.read_csv(source)

def validate(data):
    required=NUM+list(ORDER)
    missing=set(required)-set(data.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    data=data[required].copy() # restrict exports to expected fields
    for c in NUM:
        converted=pd.to_numeric(data[c],errors='coerce')
        if (data[c].notna() & converted.isna()).any(): raise ValueError(f'Invalid numeric values in {c}')
        if (converted.notna() & (~np.isfinite(converted) | (converted<=0))).any(): raise ValueError(f'Non-positive or non-finite values in {c}')
        data[c]=converted
    if (data.Sleep_Hours>24).any(): raise ValueError('Sleep duration exceeds 24 hours.')
    for c, options in ORDER.items():
        invalid=set(data[c].dropna().unique())-set(options)
        if invalid: raise ValueError(f'Unexpected categories in {c}: {invalid}')
    if data.empty: raise ValueError('CSV has no records.')
    if not data.Hypertension.isin(['Yes','No']).any(): raise ValueError('No valid hypertension outcomes.')
    return data

def prevalence(data, factors):
    valid=data[data.Hypertension.isin(['Yes','No'])].copy()
    for c in factors: valid[c]=valid[c].fillna('Missing')
    g=valid.groupby(factors,observed=True).Hypertension.agg(n='size',yes=lambda s:s.eq('Yes').sum()).reset_index()
    g['no']=g.n-g.yes; p=g.yes/g.n; z=1.96
    center=(p+z*z/(2*g.n))/(1+z*z/g.n); half=z*np.sqrt(p*(1-p)/g.n+z*z/(4*g.n*g.n))/(1+z*z/g.n)
    g['Prevalence (%)']=100*p; g['Lower 95%']=100*(center-half); g['Upper 95%']=100*(center+half)
    g['Upper error']=g['Upper 95%']-g['Prevalence (%)']; g['Lower error']=g['Prevalence (%)']-g['Lower 95%']
    return g

def rate(data):
    s=data.Hypertension.dropna(); return 100*s.eq('Yes').mean()

def chart(fig):
    st.plotly_chart(fig,use_container_width=True)

def local_filter(data, cols, key):
    with st.expander('Optional analysis-specific filters'):
        for c in cols:
            options=[x for x in ORDER[c] if x in data[c].values]
            if data[c].isna().any(): options+=['Missing']
            chosen=st.multiselect(LABEL[c],options,default=options,key=f'{key}_{c}')
            data=data[data[c].fillna('Missing').isin(chosen)]
    return data

def insights(g,factor):
    if g.empty: st.info('No valid outcomes for this selection.'); return
    eligible=g[g.n>=30]
    if (g.n<30).any(): st.warning('Some groups have fewer than 30 valid outcomes; their estimates may be unstable.')
    if len(eligible)>=2:
        hi=eligible.loc[eligible['Prevalence (%)'].idxmax()]; lo=eligible.loc[eligible['Prevalence (%)'].idxmin()]
        st.markdown(f"**Observation:** {hi[factor]}: {hi['Prevalence (%)']:.1f}% (n={hi.n}); {lo[factor]}: {lo['Prevalence (%)']:.1f}% (n={lo.n}). Difference: {hi['Prevalence (%)']-lo['Prevalence (%)']:.1f} percentage points.")
        st.markdown('**Inference:** '+('The displayed groups have different observed prevalence.' if hi['Prevalence (%)']>lo['Prevalence (%)'] else 'The displayed groups have equal observed prevalence.'))
    else: st.info('At least two groups with 30 valid outcomes are needed for a stable descriptive comparison.')
    st.caption(LIMIT)

def prevalence_chart(data,factor,baseline,stack=False):
    g=prevalence(data,[factor])
    if g.empty: st.info('No valid outcomes.'); return
    if stack:
        long=g.melt(id_vars=[factor,'n'],value_vars=['yes','no'],var_name='Hypertension',value_name='Count'); long.Hypertension=long.Hypertension.map({'yes':'Yes','no':'No'}); long['Percentage']=100*long.Count/long.n
        fig=px.bar(long,x=factor,y='Percentage',color='Hypertension',barmode='stack',text=long.Percentage.map(lambda x:f'{x:.1f}%'),hover_data=['Count','n'],color_discrete_map=COLORS,category_orders=ORDER,labels=LABEL,title=f'Hypertension composition by {LABEL[factor]}')
    else:
        fig=px.bar(g,x=factor,y='Prevalence (%)',text=g['Prevalence (%)'].map(lambda x:f'{x:.1f}%'),error_y='Upper error',error_y_minus='Lower error',hover_data=['n','yes'],category_orders=ORDER,labels=LABEL,title=f'Hypertension prevalence by {LABEL[factor]}')
        fig.add_hline(y=baseline,line_dash='dash',annotation_text='Overall baseline')
    fig.update_yaxes(range=[0,110]); chart(fig); insights(g,factor)

def distribution(data,c,violin=False):
    valid=data.dropna(subset=[c,'Hypertension']);
    if valid.empty: st.info('No valid measurements.'); return
    args=dict(data_frame=valid,x='Hypertension',y=c,color='Hypertension',color_discrete_map=COLORS,category_orders=ORDER,labels=LABEL,title=f'{LABEL[c]} by hypertension status')
    chart(px.violin(**args,box=True,points=False) if violin else px.box(**args,points='outliers'))
    summary=valid.groupby('Hypertension')[c].agg(['count','median']); st.dataframe(summary.round(2))
    if len(summary)==2:
        diff=summary.loc['Yes','median']-summary.loc['No','median']; st.markdown(f'**Observation:** Median difference (Yes − No): {diff:+.2f}.')
        st.write('**Inference:** The hypertensive group has '+('a higher' if diff>0 else 'a lower' if diff<0 else 'the same')+' observed median.')
    if (summary['count']<30).any(): st.warning('Small measurement group; interpret cautiously.')
    st.caption(LIMIT)

st.title('🩺 Hypertension Data Explorer')
st.caption('Population-level educational exploration only. Not for diagnosis, individual prediction or treatment decisions.')
with st.sidebar:
    uploaded=st.file_uploader('Replacement cleaned CSV (optional)',type='csv')
try: df=validate(read_csv(uploaded if uploaded is not None else ROOT/'hypertension_cleaned_data.csv'))
except Exception as exc: st.error(str(exc)); st.stop()
with st.sidebar:
    st.header('Common cohort filters')
    if st.button('Reset filters'):
        for k in list(st.session_state):
            if k.startswith(('global_','local_')): del st.session_state[k]
        st.rerun()
    filtered=df.copy()
    for c in ['Age_Group','Gender']:
        opts=ORDER[c]+(['Missing'] if df[c].isna().any() else [])
        chosen=st.multiselect(LABEL[c],opts,default=opts,key='global_'+c)
        filtered=filtered[filtered[c].fillna('Missing').isin(chosen)]
    st.caption('Age labels follow the notebook bins: ≤30, >30–40, >40–50, >50–60, >60 years.')
if filtered.empty: st.warning('No matching records. Reset or broaden filters.'); st.stop()
baseline=rate(df); current=rate(filtered); valid=filtered.Hypertension.notna().sum()
a,b,c,d,e=st.columns(5)
a.metric('Selected records',f'{len(filtered):,}'); b.metric('Hypertension records',f'{filtered.Hypertension.eq("Yes").sum():,}'); c.metric('Selected prevalence',f'{current:.1f}%',f'{current-baseline:+.1f} pp' if valid else None); d.metric('Overall prevalence',f'{baseline:.1f}%'); e.metric('Valid outcomes',f'{valid:,}')
if valid<30: st.warning('Fewer than 30 valid outcomes in this cohort.')
st.caption('Prevalence denominators include only valid Yes/No outcomes. Baseline uses the full loaded dataset.')
section=st.radio('Section',['SECTION 1 — DATA OVERVIEW','SECTION 2 — INTERACTIVE VISUALISATION'],horizontal=True)
if section.startswith('SECTION 1'):
    page=st.radio('Overview',['Data understanding','Population overview','Data quality and records'],horizontal=True)
    if page=='Data understanding':
        st.write(f'Loaded dataset: {len(df):,} records, {len(df.columns)} variables. One row represents a supplied patient record.')
        st.dataframe(pd.DataFrame({'Variable':df.columns,'Type':df.dtypes.astype(str).values,'Non-null':df.notna().sum().values,'Unique':df.nunique().values}),hide_index=True)
        st.dataframe(df[NUM].describe().T.rename(index=LABEL).round(2)); factor=st.selectbox('Inspect category',list(ORDER),format_func=LABEL.get); st.dataframe(df[factor].value_counts(dropna=False))
    elif page=='Population overview':
        counts=filtered.Hypertension.value_counts().rename_axis('Hypertension').reset_index(name='Records'); chart(px.pie(counts,names='Hypertension',values='Records',hole=.45,color='Hypertension',color_discrete_map=COLORS,title='Recorded hypertension status'))
        chart(px.histogram(filtered,x='Age',nbins=20,labels=LABEL,title='Age distribution')); prevalence_chart(filtered,'Age_Group',baseline)
        with st.expander('Blood pressure profile'):
            st.warning('BP measurements and BP category are closely related to the recorded outcome, not independent risk evidence.')
            for c in NUM[-2:]: chart(px.histogram(filtered,x=c,labels=LABEL,title=f'Distribution of {LABEL[c]}'))
            chart(px.bar(filtered.BP_Category.value_counts().rename_axis('BP_Category').reset_index(name='Records'),x='BP_Category',y='Records',category_orders=ORDER,labels=LABEL,title='Blood pressure categories'))
            chart(px.scatter(filtered,x=NUM[-2],y=NUM[-1],color='BP_Category',labels=LABEL,title='Systolic versus diastolic blood pressure'))
    else:
        st.write('Quality checks describe the loaded CSV, not historical preprocessing. See the Colab notebook for preprocessing decisions.')
        st.metric('Exact duplicate rows',int(df.duplicated().sum())); missing=df.isna().sum(); st.metric('Missing cells',int(missing.sum())); st.dataframe(missing.rename('Missing values'))
        if missing.sum()==0: st.success('No missing cells detected.')
        else: chart(px.bar(missing[missing>0].rename_axis('Variable').reset_index(name='Missing'),x='Variable',y='Missing',title='Missing cells by variable'))
        st.dataframe(filtered,hide_index=True); st.download_button('Download selected approved fields',filtered.to_csv(index=False),'hypertension_filtered.csv','text/csv'); st.caption('Use only authorised, appropriately de-identified data. Removing unexpected columns does not guarantee anonymity.')
else:
    page=st.selectbox('Analysis',['RQ1 — Age and gender','RQ2 — Lifestyle','RQ3 — Family history','RQ4 — Clinical measurements','Clinical group comparison','Advanced visualisations','Statistical analysis'])
    if page.startswith('RQ1'):
        st.subheader('Does hypertension prevalence increase with age, and differ by gender?'); data=local_filter(filtered,['BMI_Category'],'local_rq1'); prevalence_chart(data,'Age_Group',baseline)
        g=prevalence(data,['Age_Group','Gender']); chart(px.bar(g,x='Age_Group',y='Prevalence (%)',color='Gender',barmode='group',text=g['Prevalence (%)'].map(lambda x:f'{x:.1f}%'),hover_data=['n','yes'],category_orders=ORDER,labels=LABEL,title='Hypertension prevalence by age and gender')); st.dataframe(g[['Age_Group','Gender','n','Prevalence (%)']].round(2),hide_index=True)
        if (g.n<30).any(): st.warning('Some age–gender groups are small.')
        st.caption('Clinical relevance: demographic patterns may inform population-level education. '+LIMIT)
    elif page.startswith('RQ2'):
        st.subheader('Are lifestyle habits related to hypertension?'); factor=st.selectbox('Lifestyle factor',LIFESTYLE+['Sleep_Hours'],format_func=LABEL.get); data=local_filter(filtered,[c for c in LIFESTYLE+['BMI_Category'] if c!=factor],'local_rq2_'+factor)
        if factor=='Sleep_Hours': distribution(data,factor)
        else: prevalence_chart(data,factor,baseline,stack=st.checkbox('Show 100% composition'))
        st.caption('Clinical relevance: observed lifestyle patterns may support general health education, not individual advice.')
    elif page.startswith('RQ3'):
        st.subheader('Is family history associated with hypertension?'); data=local_filter(filtered,['BMI_Category','Physical_Activity'],'local_rq3'); prevalence_chart(data,'Family_History_HTN',baseline,stack=True); st.caption('Clinical relevance: family history may provide context for population-level awareness; genetic and shared environmental influences cannot be separated here.')
    elif page.startswith('RQ4'):
        st.subheader('Do clinical measurements differ by hypertension status?'); data=local_filter(filtered,['Physical_Activity','Salt_Intake','Family_History_HTN'],'local_rq4'); c=st.selectbox('Measurement',CLINICAL,format_func=LABEL.get); distribution(data,c,violin=True); chart(px.scatter(data,x='BMI',y='Waist_Circumference_cm',color='Hypertension',color_discrete_map=COLORS,labels=LABEL,title='BMI versus waist circumference')); st.caption('Clinical relevance: compare distributions of health indicators; overlapping values cannot classify individuals.')
    elif page=='Clinical group comparison':
        factor=st.selectbox('Group by',[c for c in ORDER if c not in ['Hypertension','BP_Category']],format_func=LABEL.get); g=prevalence(filtered,[factor]); options=g[factor].tolist()
        if len(options)<2: st.info('At least two groups required.')
        else:
            a,b=st.columns(2); first=a.selectbox('First group',options); second=b.selectbox('Second group',options,index=1)
            if first==second: st.info('Select different groups.')
            else:
                selected=g[g[factor].isin([first,second])]; st.dataframe(selected[[factor,'n','yes','no','Prevalence (%)','Lower 95%','Upper 95%']].round(2),hide_index=True); fig=px.bar(selected,x=factor,y='Prevalence (%)',error_y='Upper error',error_y_minus='Lower error',labels=LABEL,title='Group prevalence with 95% Wilson intervals'); fig.add_hline(y=baseline,line_dash='dash'); chart(fig); insights(selected,factor); st.caption('Intervals describe binomial sampling uncertainty, not confounding or imputation uncertainty.')
    elif page=='Advanced visualisations':
        kind=st.selectbox('Visualisation',['Correlation','Prevalence heatmap','Sunburst','Treemap','Scatter','Box plot','Age-based line','Donut'])
        if kind=='Correlation':
            method=st.radio('Method',['Spearman','Pearson']); cols=st.multiselect('Measurements',NUM,default=NUM[:7],format_func=LABEL.get)
            if len(cols)>=2:
                corr=filtered[cols].corr(method=method.lower()).rename(index=LABEL,columns=LABEL); chart(px.imshow(corr,text_auto='.2f',zmin=-1,zmax=1,color_continuous_scale='RdBu_r',title=f'{method} correlation')); pairs=corr.where(np.triu(np.ones(corr.shape),1).astype(bool)).stack();
                if not pairs.empty: pair=pairs.abs().idxmax(); st.write(f'Largest absolute correlation: {pair[0]} / {pair[1]} ({pairs.loc[pair]:.2f}).')
                else: st.info('Insufficient variation for correlation.')
                st.caption('BP correlations are descriptive only. '+LIMIT)
        elif kind=='Prevalence heatmap':
            opts=[c for c in ORDER if c not in ['Hypertension','BP_Category']]; x=st.selectbox('Rows',opts,format_func=LABEL.get); y=st.selectbox('Columns',[c for c in opts if c!=x],format_func=LABEL.get); g=prevalence(filtered,[x,y]); g.loc[g.n<30,'Prevalence (%)']=np.nan; matrix=g.pivot(index=x,columns=y,values='Prevalence (%)'); chart(px.imshow(matrix,text_auto='.1f',zmin=0,zmax=100,title='Hypertension prevalence (%) — groups n ≥ 30')); st.dataframe(g[[x,y,'n','Prevalence (%)']].round(2),hide_index=True); st.caption('Small groups are masked in the heatmap.')
        elif kind in ['Sunburst','Treemap']:
            opts=[c for c in ORDER if c not in ['Hypertension','BP_Category']]; levels=st.multiselect('Hierarchy (2–4 levels)',opts,default=['Age_Group','Gender'],max_selections=4,format_func=LABEL.get)
            if len(levels)>=2:
                g=prevalence(filtered,levels)
                if not g.empty:
                    if kind=='Sunburst': chart(px.sunburst(g,path=levels,values='n',title='Population composition by hierarchy'))
                    else: chart(px.treemap(g,path=levels,values='n',color='Prevalence (%)',range_color=[0,100],hover_data=['yes','n'],title='Group size and hypertension prevalence'))
                    top=g.loc[g.n.idxmax()]; st.write(f'Largest leaf group: {int(top.n)} valid outcomes.'); st.caption('Area represents group size. Small groups may have unstable prevalence.')
            else: st.info('Choose at least two levels.')
        elif kind=='Scatter':
            x=st.selectbox('X',NUM,format_func=LABEL.get); y=st.selectbox('Y',[c for c in NUM if c!=x],format_func=LABEL.get); chart(px.scatter(filtered,x=x,y=y,color='Hypertension',color_discrete_map=COLORS,labels=LABEL,title=f'{LABEL[y]} versus {LABEL[x]}')); r=filtered[[x,y]].corr(method='spearman').iloc[0,1]; st.write(f'Spearman correlation: {r:.2f}' if pd.notna(r) else 'Insufficient variation.')
        elif kind=='Box plot': distribution(filtered,st.selectbox('Measurement',NUM,format_func=LABEL.get))
        elif kind=='Age-based line':
            c=st.selectbox('Measurement',NUM,format_func=LABEL.get); g=filtered.groupby('Age_Group')[c].agg(['mean','count']).reset_index(); chart(px.line(g,x='Age_Group',y='mean',markers=True,hover_data=['count'],category_orders=ORDER,labels={'mean':LABEL[c]},title='Mean measurement across age groups')); st.caption('Cross-sectional age comparison, not change over time.')
        else:
            c=st.selectbox('Category',list(ORDER),format_func=LABEL.get); g=filtered[c].fillna('Missing').value_counts().rename_axis(c).reset_index(name='Records'); chart(px.pie(g,names=c,values='Records',hole=.45,title=f'Distribution of {LABEL[c]}',color=c,color_discrete_map=COLORS if c=='Hypertension' else None)); st.write(f'Largest category: {g.iloc[0][c]} ({g.iloc[0].Records:,} records).')
        st.caption(LIMIT)
    else:
        st.subheader('Statistical evidence — original assessment dataset')
        st.caption('Independent of sidebar filters and replacement uploads. Complete-case tests on original data, unadjusted p-values; not causal evidence.')
        try: raw=read_csv(ROOT/'hypertension_dataset_5000.csv').copy()
        except Exception: st.error('Place hypertension_dataset_5000.csv alongside the app.'); st.stop()
        raw['Age_Group']=pd.cut(raw.Age,[0,30,40,50,60,np.inf],labels=ORDER['Age_Group'])
        chi=[]; mw=[]
        for v in ['Age_Group','Gender']+LIFESTYLE+['Family_History_HTN']:
            t=pd.crosstab(raw[v],raw.Hypertension); stat,p,dof,expected=chi2_contingency(t,correction=False); n=t.values.sum(); chi.append({'Variable':LABEL[v],'n':n,'Chi-square':stat,'df':dof,'p-value':p,"Cramér's V":np.sqrt(stat/(n*(min(t.shape)-1))),'Minimum expected':expected.min(),'Decision':'Significant' if p<.05 else 'Not significant'})
        for v in ['Sleep_Hours']+CLINICAL:
            a=raw.loc[raw.Hypertension=='No',v].dropna(); b=raw.loc[raw.Hypertension=='Yes',v].dropna(); u,p=mannwhitneyu(a,b,alternative='two-sided'); mw.append({'Variable':LABEL[v],'n':len(a)+len(b),'No median':a.median(),'Yes median':b.median(),'U':u,'p-value':p,'Rank-biserial':2*u/(len(a)*len(b))-1,'Decision':'Significant' if p<.05 else 'Not significant'})
        chi=pd.DataFrame(chi); mw=pd.DataFrame(mw); st.write('**Chi-square — RQ1, RQ2, RQ3**'); st.dataframe(chi.style.format({'p-value':'{:.3e}',"Cramér's V":'{:.3f}','Chi-square':'{:.3f}','Minimum expected':'{:.1f}'}),hide_index=True); chart(px.bar(chi.sort_values("Cramér's V"),x="Cramér's V",y='Variable',orientation='h',title='Categorical association strength')); st.write('**Mann–Whitney U — RQ2 sleep and RQ4**'); st.dataframe(mw.style.format({'p-value':'{:.3e}','Rank-biserial':'{:.3f}'}),hide_index=True); chart(px.bar(mw,x='Rank-biserial',y='Variable',orientation='h',title='Numerical effect sizes (negative: higher ranks in Yes group)')); st.caption('Significance threshold 0.05. Effect sizes describe association strength; no adjustment for confounding or multiple testing. Missing observations may introduce selection bias.')
st.divider(); st.caption('Hypertension Data Explorer — educational use only.')
