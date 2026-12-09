"""Narrow CSV tables and a Persian RTL report with explicit units and scope."""
from __future__ import annotations

import csv
import html
import io

import numpy as np

from .c_generator_validation import _atomic_text


def _csv(path, rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
    writer.writeheader(); writer.writerows(rows)
    _atomic_text(path, stream.getvalue(), encoding='utf-8-sig')


def _fmt(value):
    if value is None:
        return '—'
    if isinstance(value, (float, np.floating)):
        return f'{value:.4g}'
    return html.escape(str(value))


def _table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>'+html.escape(x)+'</th>' for x in headers) + (
        '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td><bdi dir="ltr">'+_fmt(x)+'</bdi></td>'
        for x in row)+'</tr>' for row in rows) + '</tbody></table></div>')


def response_svg(predicted, target):
    """Coordinates in pixels; screen y increases downwards. Mean across z/IDs."""
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_svg import FigureCanvasSVG
    mean = np.asarray(predicted).reshape(2, 20, len(target), 2).mean(axis=(0, 1))
    with matplotlib.rc_context({'svg.hashsalt':'c_conditioning_audit_v1','font.size':9}):
        figure = Figure(figsize=(7.2,4.8),layout='constrained')
        FigureCanvasSVG(figure)
        ax = figure.subplots()
        ax.scatter(target[:,0],target[:,1],marker='+',s=90,c='#167449',label='Requested gaze',zorder=3)
        ax.scatter(mean[:,0],mean[:,1],s=22,c='#b45309',label='Decoded mean gaze',zorder=3)
        ax.quiver(target[:,0],target[:,1],mean[:,0]-target[:,0],mean[:,1]-target[:,1],
                  angles='xy',scale_units='xy',scale=1,color='#8293aa',width=.003)
        for i, point in enumerate(target):
            ax.annotate(str(i+1),point,xytext=(5,5),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Screen X (pixels)',ylabel='Screen Y (pixels)',title='Mean across20 IDs and2 noise seeds')
        ax.set_aspect('equal',adjustable='box')
        ax.invert_yaxis()
        ax.grid(alpha=.2)
        ax.legend(loc='best')
        buffer=io.StringIO()
        figure.savefig(buffer,format='svg',metadata={'Date':None})
        svg=buffer.getvalue()
        figure.clear()
    return svg[svg.index('<svg'):].strip()


def write_reports(output, results, contract):
    denoising, sensitivity, decoding, response, identities = [], [], [], [], []
    for r in results:
        for d in r['denoising']:
            ci = d['delta']['ci95_equal_cluster_mean']
            denoising.append(dict(candidate=r['id'], level=d['level'], arm=d['arm'],
                correct_mse=d['correct_mse'], wrong_mse=d['wrong_mse'],
                delta_mse_row_mean=d['delta']['row_mean'],
                delta_mse_equal_component_mean=d['delta']['equal_cluster_mean'],
                ci95_low=None if ci is None else ci[0], ci95_high=None if ci is None else ci[1],
                relative_delta_percent=d['relative_delta_percent'], component_count=d['delta']['cluster_count']))
        sensitivity.append(dict(candidate=r['id'], **r['sweep']))
        identities.append(dict(candidate=r['id'], **r['identity_profile']))
        for p in r['predictors']:
            for scope, data in p['scopes'].items():
                for kind in ('real', 'synthetic', 'real_reference', 'synthetic_wrong_gaze'):
                    v = data[kind]
                    decoding.append(dict(candidate=r['id'], predictor=p['predictor'], scope=scope, signal=kind,
                        samples=v['count'], subjects=v['subject_count'], **(v['metrics'] or {})))
            v = p['grid_response']
            response.append(dict(candidate=r['id'], predictor=p['predictor'],
                mean_displacement_gain=v['mean_displacement_gain'], displacement_cosine=v['displacement_cosine'],
                displacement_coordinate_rmse_mm=v['displacement_coordinate_rmse_mm'],
                identity_prediction_spread_mm=v['identity_prediction_spread_mm'],
                horizontal_correct_direction_percent=v['axes']['horizontal']['correct_direction_percent'],
                vertical_correct_direction_percent=v['axes']['vertical']['correct_direction_percent']))
    _csv(output/'denoising.csv', denoising, ['candidate','level','arm','correct_mse','wrong_mse',
        'delta_mse_row_mean','delta_mse_equal_component_mean','ci95_low','ci95_high','relative_delta_percent','component_count'])
    _csv(output/'sensitivity.csv', sensitivity, ['candidate','gaze_feature_rms','subject_feature_rms',
        'noise_feature_rms','gaze_to_noise_ratio','subject_to_noise_ratio','gaze_response_cosine_across_seeds','feature_count'])
    _csv(output/'decoding.csv', decoding, ['candidate','predictor','scope','signal','samples','subjects',
        'coordinate_rmse_mm','mean_euclidean_mm','r2_percent','hit_rate_25mm_percent',
        'hit_rate_50mm_percent','hit_rate_100mm_percent','mean_angular_error_deg'])
    _csv(output/'gaze_response.csv', response, ['candidate','predictor','mean_displacement_gain','displacement_cosine',
        'displacement_coordinate_rmse_mm','identity_prediction_spread_mm',
        'horizontal_correct_direction_percent','vertical_correct_direction_percent'])
    _csv(output/'identity_profile.csv', identities, ['candidate','correct_subject_distance','wrong_subject_distance',
        'real_reference_distance','profile_top1_percent','real_reference_top1_percent','subject_count'])
    parts = ['<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1"><title>ارزیابی اثر شرط در مولدها</title>'
        '<style>body{font:16px/1.9 Tahoma,Segoe UI,sans-serif;margin:0;background:#f3f5f8;color:#1e293b}'
        'main{max-width:1180px;margin:auto;padding:24px}section{background:white;padding:24px;border-radius:12px;margin:20px 0}'
        'h1{font-size:26px}h2{font-size:21px}h3{font-size:17px}p{max-width:1000px}'
        'table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #dbe3eb;text-align:center}'
        'th{background:#eaf0f7}.scroll{overflow-x:auto}bdi{unicode-bidi:isolate}svg{max-width:680px;width:100%}'
        '.note{border-right:4px solid #bd791c;padding:12px;background:#fffaed}a{color:#145c99}</style><main>',
        '<h1>اثر مختصات نگاه و شناسهٔ فرد در سیگنال تولیدشده</h1>',
        f'<p>تکمیل‌شده: {len(results)} از ۷ چک‌پوینت. آموزش جدید: صفر. '
        'برای هر چک‌پوینت ۳۶۰ نمونهٔ کنترل‌شده و ۵۰۰ نمونهٔ ذخیره‌شده بررسی می‌شود.</p>',
        '<p class="note">این گزارش ارزیابی توسعه روی افراد شناخته‌شده است. «کنارگذاشته‌شده از آموزش تخمین‌زن» '
        'به حذف ردیف‌های مشترک اشاره دارد؛ استقلال ضبط یا فرد جدید را تضمین نمی‌کند. '
        'زیرمجموعهٔ سخت‌گیرانه‌ترِ بدون بلوک مشترک نیز در جدول جدا آمده است. '
        'این نتایج جایگزین ارزیابی کاربردیِ آموزش با مصنوعی و آزمون با واقعی نیست.</p>',
        '<p>خطای تخمین‌زن بر حسب میلی‌متر است. درصد برخورد، سهم خطاهای داخل شعاع مشخص است؛ '
        'درصد ضریب تعیین، دقت دسته‌بندی نیست. افزایش حساسیت سیگنال به شرط، به‌تنهایی کیفیت بیشتر را ثابت نمی‌کند.</p>',
        '<p><a href="denoising.csv">جدول خطای شرط</a> · <a href="sensitivity.csv">جدول حساسیت</a> · '
        '<a href="decoding.csv">جدول بازپیش‌بینی</a> · <a href="gaze_response.csv">جدول پاسخ نگاه</a></p>']
    for r in results:
        parts.append('<section><h2 dir="ltr">'+html.escape(r['id'])+'</h2>')
        parts.append('<p>در مقایسهٔ شرط‌ها، سیگنال نویزی، زمان و هدف ثابت‌اند. اختلاف مثبت یعنی شرط نادرست خطا را بیشتر کرده است. '
                     'مقادیر مطلقِ خطای انتشار و جریان، معیار رتبه‌بندی مشترک نیستند.</p>')
        drows = [d for d in denoising if d['candidate'] == r['id'] and d['level'] == 'all_levels']
        parts.append(_table(['شرط جابه‌جاشده','خطای درست','خطای نادرست','اختلاف؛ وزن برابر مؤلفه','کران پایین','کران بالا'],
            [[('مختصات' if d['arm']=='gaze_swap' else 'فرد'),d['correct_mse'],d['wrong_mse'],
              d['delta_mse_equal_component_mean'],d['ci95_low'],d['ci95_high']] for d in drows]))
        s = r['sweep']
        parts.append('<p>در شبکهٔ ۹ نقطه‌ای، یک نویز اولیه برای همهٔ افراد و نقاط ثابت است؛ آزمایش با دو نویز تکرار می‌شود.</p>')
        parts.append(_table(['اثر نگاه','اثر فرد','اثر نویز','نسبت نگاه به نویز','توافق پاسخ در دو بذر'],
            [[s['gaze_feature_rms'],s['subject_feature_rms'],s['noise_feature_rms'],s['gaze_to_noise_ratio'],
              s['gaze_response_cosine_across_seeds']]]))
        ident = r['identity_profile']
        parts.append('<p>برای بررسی معنای تغییر هویت، پروفایل ویژگی‌های تولیدی با پروفایل واقعیِ هر فرد در همان '
                     'زیرمجموعهٔ نقاط مقایسه می‌شود. این تطبیق توصیفی است و یک دسته‌بند آموزش‌دیده نیست.</p>')
        parts.append(_table(['فاصله تا فرد درست','فاصله تا افراد دیگر','فاصلهٔ واقعی با مرجع واقعی',
                             'تطبیق هویت مصنوعی؛ درصد','تطبیق هویت مرجع واقعی؛ درصد'],
            [[ident['correct_subject_distance'],ident['wrong_subject_distance'],ident['real_reference_distance'],
              ident['profile_top1_percent'],ident['real_reference_top1_percent']]]))
        for p in r['predictors']:
            parts.append('<h3 dir="ltr">'+html.escape(p['predictor'])+' · real-only30</h3>')
            for scope, label in [('row_heldout','ردیف‌های خارج از آموزش تخمین‌زن'),
                                 ('block_heldout','بلوک‌های خارج از آموزش تخمین‌زن؛ زیرمجموعهٔ محدود')]:
                parts.append('<p>'+label+'</p>')
                rows = []
                for key, title in [('real','واقعی؛ پنل اصلی'),('synthetic','مصنوعی؛ شرط درست'),
                                   ('synthetic_wrong_gaze','مصنوعی؛ برچسب جابه‌جاشده'),('real_reference','واقعی؛ پنل مرجع')]:
                    v = p['scopes'][scope][key]; m = v['metrics'] or {}
                    rows.append([title,v['count'],v['subject_count'],m.get('coordinate_rmse_mm'),
                                 m.get('hit_rate_50mm_percent'),m.get('r2_percent')])
                parts.append(_table(['داده','تعداد','افراد','خطای مختصات؛ میلی‌متر','برخورد در ۵۰ میلی‌متر؛ درصد','ضریب تعیین؛ درصد'],rows))
            v = p['grid_response']
            parts.append(_table(['بهرهٔ جابه‌جایی','توافق جهت','درصد جهت درست افقی','درصد جهت درست عمودی'],
                [[v['mean_displacement_gain'],v['displacement_cosine'],v['axes']['horizontal']['correct_direction_percent'],
                  v['axes']['vertical']['correct_direction_percent']]]))
            parts.append('<p>بهرهٔ نزدیک یک یعنی اندازهٔ جابه‌جاییِ پیش‌بینی‌شده به درخواست نزدیک است؛ '
                         'بهرهٔ نزدیک صفر یعنی پاسخ بازپیش‌بینی‌شده کم است. عملکرد خود تخمین‌زن نیز باید در نظر گرفته شود.</p>')
            grid_path = output/'grid_conditions.npz'
            prediction_path = output/r['id']/(p['predictor']+'_grid_predictions.npz')
            if grid_path.exists() and prediction_path.exists():
                with np.load(grid_path, allow_pickle=False) as a, np.load(prediction_path, allow_pickle=False) as b:
                    svg = response_svg(b['xy'], a['xy_pixels'])
                name = p['predictor']+'_gaze_response.svg'
                _atomic_text(output/r['id']/name, svg)
                parts.append(svg)
        parts.append('</section>')
    parts.append('<p>بازه‌ها با بازنمونه‌گیری مؤلفه‌های منبع محاسبه شده‌اند. آزمون‌ها اکتشافی‌اند و اصلاح چندمقایسه‌ای ندارند. '
                 'هیچ آستانهٔ خودکار قبول یا رد مولد تعیین نشده است.</p></main></html>')
    _atomic_text(output/'report.html', ''.join(parts))
