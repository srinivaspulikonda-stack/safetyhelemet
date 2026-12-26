import api from './api';

export const vehicleService = {
  async getVehicles(params) {
    const { data } = await api.get('/vehicles', { params });
    return data;
  },
  async updatePlateFine(id, payload) {
    const { data } = await api.patch(`/vehicles/${id}`, payload);
    return data;
  },
  async deleteVehicle(id) {
    const { data } = await api.delete(`/vehicles/${id}`);
    return data;
  },
  async clearVehicles(params) {
    const { data } = await api.delete('/vehicles', { params });
    return data;
  },
  async exportVehicles(params, format = 'csv') {
    const response = await api.get('/vehicles/export', {
      params: { ...params, format },
      responseType: 'blob',
    });
    const disposition = response.headers['content-disposition'] || '';
    const match = disposition.match(/filename="?([^"]+)"?/i);
    const filename = match ? match[1] : `captured_vehicles.${format}`;
    const url = URL.createObjectURL(response.data);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  },
};
