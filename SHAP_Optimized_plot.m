function [shapValues1]=SHAP_Optimized_plot(shapValues,SHAP_test_x_feature_label,SHAP_test_y_feature_label,featureNames,targetVarName,color_get,feature_show_max)
if isstring(featureNames), featureNames = cellstr(featureNames); end
if ischar(targetVarName), targetVarName = string(targetVarName); end
isAllEnglish = ~isempty(regexp(targetVarName, '^[A-Za-z]+$', 'once'));
disp('@作者：公众号：Lvy的口袋')
if isAllEnglish
    % 字体（Times New Roman）
    fontname='Times New Roman';
    % set(groot, 'defaultAxesFontName', 'Times New Roman');
    % set(groot, 'defaultTextFontName', 'Times New Roman');
else
     fontname='Helvetica';
    % set(groot, 'defaultAxesFontName', 'Helvetica');
    % set(groot, 'defaultTextFontName', 'Helvetica');    
end
X=SHAP_test_x_feature_label;
y=SHAP_test_y_feature_label;

viz_cfg.title_font  = 11;
viz_cfg.axis_font   = 11;
viz_cfg.tick_font   = 11;
viz_cfg.legend_font = 11;
viz_cfg.cbar_font   = 11;

viz_cfg.main_cbar_width  = 0.02;
viz_cfg.main_cbar_gap    = 0.010;

viz_cfg.dep_cbar_width   = 0.008;
viz_cfg.dep_cbar_gap     = 0.004;
viz_cfg.dep_tick_len     = 2;


%% ------------------------- 计算 Mean(|SHAP|) 并排序 --------------------------
meanAbs = mean(abs(shapValues), 1);           % 1×M
[sortedImp, idxSort] = sort(meanAbs, 'descend');
sortedNames = featureNames(idxSort);
M=size(shapValues,2);
% feature_show_max = 12;                      % 对应你 Python 的 feature_show_max
if M > feature_show_max
    topIdx = idxSort(1:feature_show_max-1);
    otherIdx = idxSort(feature_show_max:end);

    sortedNames = [featureNames(topIdx), {'Other features'}];
    sortedImp   = [meanAbs(topIdx), sum(meanAbs(otherIdx))];

    % 蜂群图只对真实特征画点，“Other features”不画
    % idxForBeeswarm = topIdx;
    shapValues1=[shapValues(:,topIdx),sum(shapValues(:,otherIdx)')'];
    X1=[X(:,topIdx),sum(X(:,otherIdx)')'];
else
    % idxForBeeswarm = idxSort;
    shapValues1=shapValues(:,idxSort);
    X1=X;
end

K = numel(sortedNames);  % 条形图/ytick长度

% 右侧依赖图：取重要性最大的 6 个真实特征（不包含 Other）
if M >= 6
    top6 = idxSort(1:6);     % 从大到小
else
    top6 = idxSort;
end


%% ---------------------------- 创建画布与布局 --------------------------------

figure('Color','w','Position',[100 80 500 600]);

% 左侧大图：跨 3 行 2 列
ax_summary = gca;
ax_summary.Position(1) = 0.25;   % 左边距（默认大概 0.13）
ax_summary.Position(3) = 0.68;   % 相应缩小宽度，保持整体不超
hold(ax_summary,'on');
cmap = color_get;  % 
colormap(cmap);
% ------------------------- 左侧：蜂群散点（手工 jitter） ----------------------
% Y 轴位置：1..K（与条形图一致）
yticks(ax_summary, 1:K);
yticklabels(sortedNames(length(sortedNames):-1:1));
ylim([0.3,K+0.7])
set(ax_summary,'FontSize',viz_cfg.tick_font);

% 颜色：按特征值（X）上色，因此需要统一一个 Normalize

xmin1 = min(shapValues1,[],'all');
xmax1 = max(shapValues1,[],'all');
max_abs=max(abs(xmin1),abs(xmax1));
xlim([xmin1-0.3*max_abs,xmax1+0.1*max_abs])
% 蜂群：只画真实特征行（不画 Other features）
for row = 1:size(shapValues1,2)
    % featIdx = idxForBeeswarm(row);
    shap_col = shapValues1(:, row);
    feat_val = X1(:, row);

    jitter = 0.08 * randn(size(shapValues1,1), 1);
    jitter = max(min(jitter, 0.25), -0.25);
    y_pos  = size(shapValues1,2)-row + jitter+1;

    xmin = min(feat_val);
    xmax = max(feat_val);
    if xmax == xmin
        xmax = xmin + 1e-6;
    end
    % 将 feat_val 映射到 1..256
    cind = 1 + round( (feat_val - xmin) ./ (xmax - xmin) * 255 );
    cind = max(1, min(256, cind));
    cRGB = cmap(cind, :);

    scatter(ax_summary, shap_col, y_pos, 20, cRGB, 'filled', ...
        'MarkerFaceAlpha',0.8, 'MarkerEdgeAlpha',0.0);
end

xlabel(ax_summary, 'SHAP value (impact on model output)', 'FontSize', viz_cfg.axis_font);
grid(ax_summary,'on');
ax_summary.Box='on';
ax_summary.XGrid = 'on';
ax_summary.YGrid = 'off';
ax_summary.GridColor = [0.7 0.7 0.7];   % 浅灰色（RGB 取值 0~1）
ax_summary.GridAlpha = 0.4;             % 透明度（0~1，越小越淡）
ax_summary.XMinorTick = 'off';
ax_summary.YMinorTick = 'off';
ax_summary.TickLength = [0 0];
% ax_summary.XTick =[];
% ax_summary.YTick =[];
ax_summary.GridLineStyle = '--';
ax_summary.GridAlpha = 0.6;
set(ax_summary,'FontSize',viz_cfg.tick_font,'FontName',fontname);
%
% ------------------------- 顶部叠加条形图（twiny效果） ------------------------
% MATLAB 用 overlay axes 实现 “twiny”
pos = ax_summary.Position;
ax_bar = axes('Position',pos, 'Color','none', ...
    'XAxisLocation','top','YAxisLocation','right', ...
    'YTick',[], 'Box','off');
hold(ax_bar,'on');

% 条形
barColor = cmap(round(0.8*256),:);  % 对应 color_map(0.8)
bh = barh(ax_bar, 1:K, sortedImp, 0.6);
bh.FaceColor = barColor;
bh.FaceAlpha = 0.35;
bh.EdgeColor = 'none';
ylim([0.3,K+0.7])
% 百分比
vals = sortedImp(:);
pct = vals / sum(vals) * 100;
x_anchor = max(vals) * 1.05;
for i = K:-1:1
    text(ax_bar, x_anchor*0.015, i, sprintf('%.1f%%', pct(i)), ...
        'HorizontalAlignment','left','VerticalAlignment','middle', ...
        'FontSize',11,'Color','k','FontName',fontname);
end

xlim(ax_bar, [0, x_anchor*1.15]);
xlabel_str = [char(targetVarName{1}), '  Mean(|SHAP|) value'];
% xlabel_str=[targetVarName(1),'  ', 'Mean(|SHAP|) value'];
% disp(xlabel_str)
xlabel(ax_bar,xlabel_str, 'FontSize', viz_cfg.axis_font,'Interpreter','none');
set(ax_bar,'FontSize',viz_cfg.tick_font,'FontName',fontname);
ax_bar.YDir = 'reverse'; % 让条形与左侧 ytick 同方向对齐
ax_bar.XMinorTick = 'off';
ax_bar.YMinorTick = 'off';
ax_bar.TickLength = [0 0];
% ----------------------------- 左侧主色条（Feature value） --------------------
% 单独放一个窄 axes 来放 colorbar
% cb1.Position(3) = cb1.Position(3) * 1.2;   % 再放大 20%
% viz_cfg.main_cbar_width = 0.1;
% cax_main = axes('Position',[pos(1)+pos(3), pos(2), viz_cfg.main_cbar_width, pos(4)], ...
%     'Visible','off');
pos_new = pos;
pos_new(3) = pos(3) - 0.05;   % 给 colorbar + gap 让空间
set(ax_summary, 'Position', pos_new);
set(ax_bar,     'Position', pos_new);

% 再放 colorbar
cax_main = axes('Position', ...
    [pos_new(1)+pos_new(3)-0.18, pos_new(2), 0.30, pos_new(4)], ...
    'Visible','off');
cb1 = colorbar(cax_main);
cb1.Label.String = 'Feature value';
cb1.Label.FontName = fontname;
cb1.Label.FontSize = viz_cfg.cbar_font;
cb1.Label.Rotation = 90;              % 竖排（默认也是 90）
cb1.Label.HorizontalAlignment = 'center';
cb1.Label.VerticalAlignment   = 'middle';
cb1.Ticks = [];             
cb1.Box = 'off';

%% --------------------------- 右侧：Top6 依赖图（3×2） -------------------------
%%
 figure('Color','w','Position',[100 80 600 600]);
n1=3;n2=2;
if numel(top6)<4
    n1=2;n2=2;
end

for k = 1:numel(top6)
    subplot(n1,n2,k)
    ax = gca; hold(ax,'on');

    featIdx = top6(k);
    x_val = X(:, featIdx);
    y_val = shapValues(:, featIdx);

    scatter(ax, x_val, y_val, 20, y, 'filled', ...
        'MarkerFaceAlpha',0.8,'MarkerEdgeAlpha',0.0);

    yline(ax, 0, '--', 'Color',[0.5 0.5 0.5], 'LineWidth',1.2);

    % 绘制临界转折点，即特征对输出的正负影响
    [index_zhuan]=find(abs(y_val)==min(abs(y_val)));
    if min(abs(y_val))<=0.05
        xline(x_val(index_zhuan(1)),'--', 'Color','red', 'LineWidth',1.2)
    end

    xlabel(ax, featureNames{featIdx}, 'FontSize',11,'Interpreter','none');
    ylabel(ax, 'SHAP Value', 'FontSize', 11);
    % set(ax,'FontSize',12);
    set(ax,'FontName',fontname);
    

    drawnow;

    % —— 绑定到当前子图的 colorbar（关键）——
    cb = colorbar(ax, 'eastoutside');
    cb.Box = 'off';
    cb.Title.String = char(targetVarName);
    cb.Title.Interpreter = 'none'; 
    cb.Title.FontSize = 11;
    ax.XGrid='on';
    set(cb,'FontName',fontname);

    % —— 调整布局：缩小子图 + 挪色条 —— 
    p = ax.Position;
    gap      = 0.03;
    cb_width = 0.02;

    ax.Position = [p(1), p(2), p(3)-cb_width-gap, p(4)];
    drawnow;

    cb.Position(1) = ax.Position(1) + ax.Position(3) + gap;
    cb.Position(2) = ax.Position(2);
    cb.Position(3) = cb_width;
    cb.Position(4) = ax.Position(4);
    cmap = color_get;  % 
    colormap(cmap);
end
%%
top2=top6(1:2);
n1=2;n2=1;
% if numel(top2)<=2
%     n1=3;n2=1;
% end
figure('Color','w','Position',[100 80 400 450]);
for k = 1:numel(top2)
    
    subplot(n1,n2,k)
    % figure
    ax = gca; hold(ax,'on');

    featIdx = idxSort(k);
    x_val = X(:, featIdx);
    y_val = shapValues(:, featIdx);

    y1=y-min(y)+max(abs(y))*0.01;
    h3=scatter(ax, x_val, y_val, 20, y, 'filled', ...
        'MarkerFaceAlpha',0.8,'MarkerEdgeAlpha',0.0);
    %
    % x_grid = linspace(min(x_val), max(x_val), 50)';
    % tbl_grid = table(x_grid, 'VariableNames', {'x'});
    % gamMdl = fitrgam(x_val,y_val, 'FitStandardDeviation', true);
    % gamMdl = fitrgam(x_val, y_val, ...
    %     'MaxNumSplitsPerPredictor', 4, ...
    %     'NumTreesPerPredictor', 20, ...
    %     'FitStandardDeviation', true);
    %     % 3) 预测均值与 95% 置信区间
    %     % 注：predict 可返回预测区间（Prediction Interval），这里用 95%
    %     [y_fit, ~,y_CI] = predict(gamMdl, x_grid, 'Alpha', 0.05);

    x1 = x_val(:);  y1 = y_val(:);
    % mdl = fitlm(x, y, 'poly3');   % 二次多项式
    mdl = fitlm(x1, y1, 'poly4');   % 二次多项式
    % 预测 + 95% 置信区间（均值CI）
    x_grid = linspace(min(x1), max(x1), 50)';
    [y_fit, y_CI] = predict(mdl, x_grid, 'Alpha', 0.05);
    h1=fill([x_grid; flipud(x_grid)], [y_CI(:,1); flipud(y_CI(:,2))], ...
        cmap(240,:), 'EdgeColor', 'none', 'FaceAlpha', 0.15);
    hold on
    h2=plot(x_grid, y_fit,'Color',cmap(240,:), 'LineWidth', 2);
    hold on

    % h1=
    yline(ax, 0, '--', 'Color',[0.5 0.5 0.5], 'LineWidth',1.2);
    hold on

    % 绘制临界转折点，即特征对输出的正负影响
    % [index_zhuan]=find(abs(y_val)==min(abs(y_val)));
    % if min(abs(y_val))<=0.05
    %     xline(x_val(index_zhuan(1)),'--', 'Color','red', 'LineWidth',1.2)
    % end   
    coef = mdl.Coefficients.Estimate;
    p = flipud(coef);   % [b4 b3 b2 b1 b0]
    x0 = roots(p);
    x0_real = real(x0(abs(imag(x0)) < 1e-6));
    xmin = min(x_val);
    xmax = max(x_val);

    x0_valid = x0_real(x0_real >= xmin & x0_real <= xmax);

    disp(['特征 ',featureNames{featIdx},'***********SHAPValues 正负影响转折点'])
    disp(x0_valid)
    if ~isempty(x0_valid)
        xline(x0_valid,'--', 'Color','red', 'LineWidth',1)
    end

    xlabel(ax, featureNames{featIdx}, 'FontSize',11,'Interpreter','none');
    ylabel(ax, 'SHAP Value', 'FontSize', 11);
    % set(ax,'FontSize',12);
    set(ax,'FontName',fontname);

    drawnow;

    % —— 绑定到当前子图的 colorbar（关键）——
    cb = colorbar(ax, 'eastoutside');
    cb.Box = 'off';
    cb.Title.String = char(targetVarName);
    cb.Title.Interpreter = 'none'; 
    cb.Title.FontSize = 11;
    ax.XGrid='on';

    % —— 调整布局：缩小子图 + 挪色条 ——
    p = ax.Position;
    gap      = 0.02;
    cb_width = 0.015;

    ax.Position = [p(1), p(2), p(3)-cb_width-gap, p(4)];
    drawnow;

    cb.Position(1) = ax.Position(1) + ax.Position(3) + gap;
    cb.Position(2) = ax.Position(2);
    cb.Position(3) = cb_width;
    cb.Position(4) = ax.Position(4);
    cmap = color_get;  %
    colormap(cmap);

    legend([h2, h1, h3], ...
        {'GAM fit', '95% CI', 'SHAP Values'}, ...
        'Location', 'best', ...
        'Box', 'off', 'FontSize', 10);
end
end