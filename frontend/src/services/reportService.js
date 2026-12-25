import api from './api';

export const reportService = {
  async getSummary(params) {
    const { data } = await api.get('/reports/summary', { params });
    return data;
  },
  async getDaily(params) {
    const { data } = await api.get('/reports/daily', { params });
    return data;
  },
  async getWeekly(params) {
    const { data } = await api.get('/reports/weekly', { params });
    return data;
  },
  async getMonthly(params) {
    const { data } = await api.get('/reports/monthly', { params });
    return data;
  },
  async exportReport(params, format = 'csv') {
    const response = await api.get('/reports/export', {
      params: { ...params, format },
      responseType: 'blob',
    });
    const disposition = response.headers['content-disposition'] || '';
    const match = disposition.match(/filename="?([^"]+)"?/i);
    const filename = match ? match[1] : `safety_helmet_report.${format}`;
    const url = URL.createObjectURL(response.data);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  },
  async exportCsv(params) {
    return this.exportReport(params, 'csv');
  },
};
