import os
import json
import csv

def format_score(x):
  if isinstance(x, float):
    return round(x, 3)
  return x

def collect_results_as_dict_for_folder(result_config):
  result_folder = os.path.join('results', result_config['folder'])
  json_filenames = [
    os.path.join(result_folder, s)
    for s in os.listdir(result_folder)
    if s.endswith('.json') and os.path.isfile(os.path.join(result_folder, s))
  ]
  if len(json_filenames) == 0:
    raise Exception('no JSON files found in ' + result_folder)
  if len(json_filenames) > 1:
    raise Exception('multiple JSON files found (expected one) in ' + result_folder)
  expected_layers = {'abstract', 'author', 'keywords', 'manuscript_title', 'section_paragraph'}
  renamed_layers = {
    'manuscript_title': 'title',
    'section_paragraph': 'paragraph'
  }
  with open(json_filenames[0], 'r') as f:
    result = json.load(f)
    layers = [s for s in result['output_layer_labels'] if s in expected_layers]
    f1_list = result['f1']
    d = {
      'method': result_config['method'],
      'base_loss': result_config['base_loss'],
      'gen_loss': result_config['gen_loss'],
      'F1_micro': format_score(result['micro_f1']),
      'F1_macro': format_score(result['macro_f1'])
    }
    d.update({
      'F1_' + str(renamed_layers.get(k, k)): format_score(f1_list[i])
      for i, k in enumerate(layers)
    })
    return d

def collect_results_as_dict(results_config):
  return [collect_results_as_dict_for_folder(c) for c in results_config]

def reduce_float_props(results, fn, keys):
  d = dict()
  for result in results:
    for key in keys:
      value = result.get(key)
      if isinstance(value, float):
        if key in d:
          d[key] = fn(value, d[key])
        else:
          d[key] = value
  return d

def is_close(a, b, threshold=0.001):
  return isinstance(a, float) and isinstance(b, float) and abs(a - b) <= threshold

def format_html_table(results, fieldnames):
  mins = reduce_float_props(results, min, fieldnames)
  maxs = reduce_float_props(results, max, fieldnames)
  return '''
<link rel="stylesheet" href="results.css">
<table>
  <thead>
    {}
  </thead>
  <tbody>
    {}
  </tbody>
</table>
<p>
  Quantitative results: highest values in <span class="is_max">bold</span>;
    lowest in <span class="is_min">red</span>
</p>
  '''.strip().format(
    '<tr>{}</tr>'.format(
      ''.join([
        '<th class="{}">{}</th>'.format(k, k)
        for k in fieldnames
      ])
    ),
    '\n'.join([
      '<tr>{}</tr>'.format(
        ''.join([
          '<td class="{} {} {} {}">{}</td>'.format(
            k,
            'type_{}'.format(type(result.get(k)).__name__),
            'is_max' if is_close(result.get(k), maxs.get(k)) else '',
            'is_min' if is_close(result.get(k), mins.get(k)) else '',
            result.get(k) or ''
          )
          for k in fieldnames
        ])
      )
      for result in results
    ])
  )

def main():
  results_config = [{
    'method': 'pix2pix RGB',
    'base_loss': 'L1',
    'gen_loss': 'PatchGAN',
    'folder': 'rgb-selected-channels'
  }, {
    'method': 'separate channels',
    'base_loss': 'L1',
    'gen_loss': 'PatchGAN',
    'folder': 'separate-channels'
  }, {
    'method': 'separate channels',
    'base_loss': 'softmax + cross entropy',
    'gen_loss': 'PatchGAN',
    'folder': 'separate-channels-ce'
  }, {
    'method': 'separate channels',
    'base_loss': 'softmax + cross entropy',
    'gen_loss': 'PatchGAN / separate channels',
    'folder': 'separate-channels-ce-sep-discrim-channels'
  }, {
    'method': 'separate channels',
    'base_loss': 'softmax + cross entropy',
    'gen_loss': 'PatchGAN / separate discriminators',
    'folder': 'separate-channels-ce-sep-discriminators'
  }, {
    'method': 'separate channels',
    'base_loss': 'softmax + cross entropy',
    'gen_loss': 'none',
    'folder': 'separate-channels-ce-no-gan'
  }]
  fieldnames = [
    'method', 'base_loss', 'gen_loss',
    'F1_abstract', 'F1_author', 'F1_keywords', 'F1_title', 'F1_paragraph',
    'F1_micro', 'F1_macro'
  ]
  results = collect_results_as_dict(results_config)
  with open('results/results.csv', 'w') as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(results)
  with open('results/results.html', 'w') as f:
    f.write(format_html_table(results, fieldnames))

if __name__ == '__main__':
  main()
